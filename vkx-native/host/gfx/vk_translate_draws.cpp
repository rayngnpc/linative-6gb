#include "gfx/vk_translate_internal.h"
#include "gfx/ab_toggle.h"
#include "gfx/indirect_guard_caps.h"

namespace host::gfx::xlat_detail {

__attribute__((always_inline)) void Translator::fill_vertex_binding(uint32_t slot, VkBuffer& buf, VkDeviceSize& off,
                                                                    VkDeviceSize& size, VkDeviceSize& stride) {
    buf = VK_NULL_HANDLE;
    off = 0, size = VK_WHOLE_SIZE, stride = 0;
    if (slot == kStandInVertexSlot) { // the game's stand-in element: a constant (0, 0, 0, 1), stride 0
        if (standin_offset_ == ~0ull) {
            static const uint32_t k[8] = {0, 0, 0, 0x3f800000u, 0, 0, 0, 1};
            static_assert(kStandInIntegerOffset == 16);
            standin_offset_ =
                place_root_table(reinterpret_cast<const uint8_t*>(k), sizeof k) - ctx_.root_tables().gpu(0);
        }
        buf = ctx_.root_tables().buffer();
        off = standin_offset_;
        size = 32;
    } else if ((st_.vbs_set_mask & (1u << slot)) != 0u) {
        if (const D3D12VertexBufferView& w = st_.vbs[slot]; w.buffer_location && w.size_in_bytes) {
            const memory::GpuSpan s = cached_span(vb_span_, w.buffer_location, w.size_in_bytes);
            buf = s.buffer, off = s.offset, size = w.size_in_bytes, stride = w.stride_in_bytes;
        }
    }
}

void Translator::bind_vertex_buffers_multi(uint32_t rem) {
    while (rem) {
        const uint32_t first = uint32_t(__builtin_ctz(rem));
        uint32_t run_start = first;
        uint32_t count = 0;
        VkBuffer bufs[32];
        VkDeviceSize offs[32], sizes[32], strides[32];
        uint32_t slot = first;
        while (slot < 32 && (rem & (1u << slot))) {
            rem &= ~(1u << slot);
            VkBuffer buf;
            VkDeviceSize off, size, stride;
            fill_vertex_binding(slot, buf, off, size, stride);
            const bool same = (bound_vb_valid_mask_ & (1u << slot)) != 0u && bound_vb_[slot].buf == buf &&
                              bound_vb_[slot].off == off && bound_vb_[slot].size == size &&
                              bound_vb_[slot].stride == stride;
            if (same) {
                if (count > 0) {
                    flush_indirect_draw_run_if_active();
                    record_cmd(vkCmdBindVertexBuffers2, run_start, count, bufs, offs, sizes, strides);
                    ++stats_.dyn_state_cmds;
                    count = 0;
                }
                ++slot;
                run_start = slot;
                continue;
            }
            if (count == 0)
                run_start = slot;
            bufs[count] = buf;
            offs[count] = off;
            sizes[count] = size;
            strides[count] = stride;
            bound_vb_[slot] = {buf, off, size, stride};
            bound_vb_valid_mask_ |= 1u << slot;
            ++count;
            ++slot;
        }
        if (count > 0) {
            flush_indirect_draw_run_if_active();
            record_cmd(vkCmdBindVertexBuffers2, run_start, count, bufs, offs, sizes, strides);
            ++stats_.dyn_state_cmds;
        }
    }
}

memory::GpuSpan Translator::resolve_indirect_checked(SpanCache& cache, uint64_t va, uint64_t bytes, bool is_count,
                                                     const char* kind, const memory::GpuSpan* pre_span) {
    if (__builtin_expect(RuntimeInvariants::enabled(), 0))
        return inv_resolve_indirect_cold(cache, va, bytes, is_count, kind);
    if (g_indirect_span_reuse_enabled && pre_span && pre_span->buffer && pre_span->bytes >= bytes) {
        if (__builtin_expect(ctx_.gpu_memory().has_mem_watch(), 0))
            note_mem_watch_bind_cold(va, bytes, is_count ? "indirect_count" : "indirect_arg", false);
        if (__builtin_expect(ctx_.checking_mode(), 0))
            note_frame_suffix_read_cold(va, bytes, is_count ? "indirect_count" : "indirect_arg");
        if (__builtin_expect(detailed_fault_, 0))
            note_segment_buffer_use_cold(pre_span->device_address, bytes);
        ++indirect_span_reuses_;
        return *pre_span;
    }
    ++indirect_span_resolves_;
    return cached_span(cache, va, bytes);
}

namespace {

VkViewport vk_viewport(const D3D12Viewport& v) {
    // D3D's y points down: a negative height flips it and keeps D3D's winding.
    return {v.top_left_x, v.top_left_y + v.height, v.width, -v.height, v.min_depth, v.max_depth};
}

VkRect2D vk_scissor(const D3D12Rect& r) {
    const int32_t x = std::max(0, r.left), y = std::max(0, r.top);
    return {{x, y}, {uint32_t(std::max(0, r.right - x)), uint32_t(std::max(0, r.bottom - y))}};
}

} // namespace

void Translator::apply_viewport_scissor(const CmdDraw* c, uint32_t dirty) {
    if (st_.viewport_count == 0 || st_.scissor_count == 0)
        stop_close("draw (list slot %llu) with no viewport or no scissor rectangle set (list slots 21, 22)", c->slot);
    if (st_.viewport_count != st_.scissor_count || st_.viewport_count > State::kMaxViewports)
        stop_close("draw with %llu viewports and %llu scissor rectangles (Vulkan draws them in pairs, 16 at most)",
                   st_.viewport_count, st_.scissor_count);
    const uint32_t n = st_.viewport_count;
    if (dirty & kDirtyViewport) {
        const D3D12Viewport* vp = st_.viewports;
        VkViewport v[16];
        for (uint32_t i = 0; i < n; ++i)
            v[i] = vk_viewport(vp[i]);
        if (!vp_valid_ || n != bound_vp_count_ || std::memcmp(v, bound_vps_, size_t(n) * sizeof(VkViewport)) != 0) {
            flush_indirect_draw_run_if_active();
            record_cmd(vkCmdSetViewportWithCount, n, v);
            std::memcpy(bound_vps_, v, size_t(n) * sizeof(VkViewport));
            bound_vp_count_ = n;
            vp_valid_ = true;
            ++stats_.dyn_state_cmds;
        }
    }
    if (dirty & kDirtyScissor) {
        const D3D12Rect* sc = st_.scissors;
        VkRect2D r[16];
        for (uint32_t i = 0; i < n; ++i)
            r[i] = vk_scissor(sc[i]);
        if (!sc_valid_ || n != bound_sc_count_ || std::memcmp(r, bound_scs_, size_t(n) * sizeof(VkRect2D)) != 0) {
            flush_indirect_draw_run_if_active();
            record_cmd(vkCmdSetScissorWithCount, n, r);
            std::memcpy(bound_scs_, r, size_t(n) * sizeof(VkRect2D));
            bound_sc_count_ = n;
            sc_valid_ = true;
            ++stats_.dyn_state_cmds;
        }
    }
}

void Translator::begin_rendering(const CmdDraw* c) {
    VkRenderingAttachmentInfo col[8]{};
    VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    VkRenderingAttachmentInfo stencil{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    VkExtent2D ext{~0u, ~0u};
    uint32_t layers = ~0u;
    ImageView* rtv_views[8] = {};
    ImageView* dsv_view = nullptr;
    Image* needed_imgs[9] = {};
    uint32_t needed_count = 0;
    auto attach = [&](VkRenderingAttachmentInfo& a, ImageView* v) {
        use_image(v->image, /*volatile_uav_ref=*/false, /*is_write=*/true);
        a.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        a.imageView = ctx_.ensure_image_view(v);
        a.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        a.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        const VkExtent2D e = view_extent(v);
        ext = {std::min(ext.width, e.width), std::min(ext.height, e.height)};
        layers = std::min(layers, v->key.layer_count);
    };
    for (uint32_t i = 0; i < st_.rtv_count; ++i) {
        col[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO; // an unbound slot: no attachment
        if (st_.rtvs[i].descriptor_kind() != DescriptorKind::Null) {
            ImageView* v = view_of(st_.rtvs[i], DescriptorKind::Rtv, "OMSetRenderTargets");
            rtv_views[i] = v;
            needed_imgs[needed_count++] = v->image;
            attach(col[i], v);
        }
    }
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    uint32_t dsv_flags = kDsvFlagNone;
    if (st_.has_dsv) {
        dsv_view = view_of(st_.dsv, DescriptorKind::Dsv, "OMSetRenderTargets");
        dsv_flags = st_.dsv.flags & kDsvFlagMask;
        needed_imgs[needed_count++] = dsv_view->image;
        if (dsv_view->image->aspects & VK_IMAGE_ASPECT_DEPTH_BIT) {
            attach(depth, dsv_view);
            if (dsv_flags & kDsvFlagReadOnlyDepth)
                depth.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
            ri.pDepthAttachment = &depth;
        }
        if (dsv_view->image->aspects & VK_IMAGE_ASPECT_STENCIL_BIT) {
            attach(stencil, dsv_view);
            if (dsv_flags & kDsvFlagReadOnlyStencil)
                stencil.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
            ri.pStencilAttachment = &stencil;
        }
    }
    if (layers == ~0u) {
        // UAV-only / rasterizer-only draw (no color and no depth/stencil attachments, e.g. voxelization or
        // visibility/shadow-tile marking): legal in D3D12 and VK_KHR_dynamic_rendering. Render area comes from the
        // active viewport or scissor extent (clamped to >= 1x1).
        layers = 1;
        uint32_t w = 0, h = 0;
        if (st_.viewport_count > 0) {
            const D3D12Viewport* vp = st_.viewports;
            const uint32_t vn = std::min(st_.viewport_count, State::kMaxViewports);
            for (uint32_t i = 0; i < vn; ++i) {
                const float x1 = vp[i].top_left_x + vp[i].width;
                const float y1 = vp[i].top_left_y + vp[i].height;
                if (x1 > 0.0f) {
                    const uint32_t iw = uint32_t(x1) + (float(uint32_t(x1)) < x1 ? 1u : 0u);
                    w = std::max(w, iw);
                }
                if (y1 > 0.0f) {
                    const uint32_t ih = uint32_t(y1) + (float(uint32_t(y1)) < y1 ? 1u : 0u);
                    h = std::max(h, ih);
                }
            }
        }
        if ((w == 0 || h == 0) && st_.scissor_count > 0) {
            const D3D12Rect* sc = st_.scissors;
            const uint32_t sn = std::min(st_.scissor_count, State::kMaxViewports);
            for (uint32_t i = 0; i < sn; ++i) {
                if (sc[i].right > 0)
                    w = std::max(w, uint32_t(sc[i].right));
                if (sc[i].bottom > 0)
                    h = std::max(h, uint32_t(sc[i].bottom));
            }
        }
        ext = {std::max(w, 1u), std::max(h, 1u)};
    }
    // If dynamic rendering is already open with the exact same resolved attachments, flags, extent, and layers
    // (e.g., A->B->A OMSetRenderTargets bounce without an intervening draw, or identical descriptors / UAV-only
    // viewport update with unchanged bounding extent), continue the active render pass without emitting
    // vkCmdEndRendering + order_attachments() + vkCmdBeginRendering.
    if (rendering_ && !pending_clear_count_ && pending_handoff_images_.empty() && graphics_packet_ == UINT32_MAX &&
        st_.rtv_count == active_rtv_count_ && dsv_view == active_dsv_ && dsv_flags == active_dsv_flags_ &&
        ext.width == active_ext_.width && ext.height == active_ext_.height && layers == active_layers_) {
        bool same_rtvs = true;
        for (uint32_t i = 0; i < active_rtv_count_; ++i) {
            if (rtv_views[i] != active_rtvs_[i]) {
                same_rtvs = false;
                break;
            }
        }
        if (same_rtvs) {
            st_.targets_changed = false;
            return;
        }
    }
    end_rendering();
    // Fold any deferred full-target clears that match a bound attachment's exact view, extent and layers into
    // LOAD_OP_CLEAR; flush any remaining unmatched clears before beginning rendering.
    if (pending_clear_count_) {
        uint32_t keep = 0;
        for (uint32_t p = 0; p < pending_clear_count_; ++p) {
            const PendingClear& pc = pending_clears_[p];
            const VkExtent2D pe = view_extent(pc.view);
            bool folded = false;
            if (pe.width == ext.width && pe.height == ext.height && pc.view->key.layer_count == layers) {
                if (!pc.is_dsv) {
                    for (uint32_t i = 0; i < st_.rtv_count; ++i)
                        if (rtv_views[i] == pc.view) {
                            col[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                            col[i].clearValue = pc.value;
                            folded = true;
                        }
                } else if (dsv_view == pc.view && (!pc.clear_depth || !(dsv_flags & kDsvFlagReadOnlyDepth)) &&
                           (!pc.clear_stencil || !(dsv_flags & kDsvFlagReadOnlyStencil))) {
                    if (pc.clear_depth && ri.pDepthAttachment) {
                        depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                        depth.clearValue.depthStencil.depth = pc.value.depthStencil.depth;
                    }
                    if (pc.clear_stencil && ri.pStencilAttachment) {
                        stencil.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                        stencil.clearValue.depthStencil.stencil = pc.value.depthStencil.stencil;
                    }
                    folded = true;
                }
            }
            if (folded)
                ++tel_clears_fused_;
            else
                pending_clears_[keep++] = pc;
        }
        pending_clear_count_ = keep;
        if (pending_clear_count_)
            flush_pending_clears();
    }
    // Apply VK_ATTACHMENT_LOAD_OP_DONT_CARE for first writable pass after a discard / alias hand-off (when no clear
    // folded), strictly when the rendered attachment's subresource range and aspect are covered by the discard.
    for (uint32_t i = 0; i < st_.rtv_count; ++i) {
        if (!rtv_views[i])
            continue;
        if (col[i].loadOp == VK_ATTACHMENT_LOAD_OP_LOAD) {
            if (consume_discarded_attachment(rtv_views[i], VK_IMAGE_ASPECT_COLOR_BIT)) {
                col[i].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
                ++tel_dont_care_loads_;
            }
        } else {
            clear_discarded_attachment(rtv_views[i], VK_IMAGE_ASPECT_COLOR_BIT);
        }
    }
    if (dsv_view) {
        if (ri.pDepthAttachment && !(dsv_flags & kDsvFlagReadOnlyDepth)) {
            if (depth.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD) {
                if (consume_discarded_attachment(dsv_view, VK_IMAGE_ASPECT_DEPTH_BIT)) {
                    depth.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
                    ++tel_dont_care_loads_;
                }
            } else {
                clear_discarded_attachment(dsv_view, VK_IMAGE_ASPECT_DEPTH_BIT);
            }
        }
        if (ri.pStencilAttachment && !(dsv_flags & kDsvFlagReadOnlyStencil)) {
            if (stencil.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD) {
                if (consume_discarded_attachment(dsv_view, VK_IMAGE_ASPECT_STENCIL_BIT)) {
                    stencil.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
                    ++tel_dont_care_loads_;
                }
            } else {
                clear_discarded_attachment(dsv_view, VK_IMAGE_ASPECT_STENCIL_BIT);
            }
        }
    }
    for (uint32_t i = 0; i < st_.rtv_count; ++i) {
        if (rtv_views[i])
            trigger_intralist_pool_handoff(rtv_views[i]->image);
    }
    if (dsv_view) {
        if (!(dsv_flags & kDsvFlagReadOnlyDepth) || !(dsv_flags & kDsvFlagReadOnlyStencil))
            trigger_intralist_pool_handoff(dsv_view->image);
        else
            (void)note_intralist_pool_handoff(dsv_view->image);
    }
    if (!pending_handoff_images_.empty())
        flush_barrier(ConsumerInfo{.domains = kDomAttachment});
    ri.renderArea = {{0, 0}, ext};
    ri.layerCount = layers;
    ri.colorAttachmentCount = st_.rtv_count;
    ri.pColorAttachments = col;
    order_attachments(needed_imgs, needed_count);
    if (__builtin_expect(graphics_packet_ != UINT32_MAX, 0)) {
        const auto keep_pre_draw = [](VkRenderingAttachmentInfo& attachment) {
            if (attachment.loadOp == VK_ATTACHMENT_LOAD_OP_DONT_CARE)
                attachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        };
        for (uint32_t i = 0; i < ri.colorAttachmentCount; ++i)
            if (rtv_views[i])
                keep_pre_draw(col[i]);
        if (ri.pDepthAttachment)
            keep_pre_draw(depth);
        if (ri.pStencilAttachment)
            keep_pre_draw(stencil);
        capture_rendering_attachments(ri, rtv_views, dsv_view);
    }
    record_cmd(vkCmdBeginRendering, &ri);
    ++stats_.render_passes_begun;
    rendering_ = true;
    st_.targets_changed = false;
    active_rtv_count_ = st_.rtv_count;
    for (uint32_t i = 0; i < st_.rtv_count; ++i)
        active_rtvs_[i] = rtv_views[i];
    active_dsv_ = dsv_view;
    active_dsv_flags_ = dsv_flags;
    active_ext_ = ext;
    active_layers_ = layers;
    if (ctx_.eds3_fo_dynamic())
        st_.dirty |= kDirtyPsoDyn;
    refresh_attachment_aliases();
}

void Translator::refresh_attachment_aliases() {
    // Placed targets bound in the active pass: bits 0..7 = RT read, bit 8 = DSV depth read, bits 9..16 = RT write,
    // bit 17 = DSV depth write, bit 18 = DSV stencil read, bit 19 = DSV stencil write.
    uint32_t rt_placed = 0;
    uint32_t dsv_mask = 0;
    const auto track_alias = [&](const Image* im) noexcept {
        return im->placed_owner.load(std::memory_order_relaxed) != 0u || (ctx_.checking_mode() && im->rt_pool_planned);
    };
    for (uint32_t i = 0; i < active_rtv_count_ && i < 8; ++i)
        if (active_rtvs_[i] && track_alias(active_rtvs_[i]->image))
            alias_rt_[i] = active_rtvs_[i]->image, alias_view_[i] = active_rtvs_[i], rt_placed |= 1u << i;
    if (active_dsv_ && track_alias(active_dsv_->image)) {
        alias_rt_[8] = active_dsv_->image;
        alias_view_[8] = active_dsv_;
        if (active_dsv_->image->aspects & VK_IMAGE_ASPECT_DEPTH_BIT) {
            dsv_mask |= 1u << 8;
            if (!(active_dsv_flags_ & kDsvFlagReadOnlyDepth))
                dsv_mask |= 1u << 17;
        }
        if (active_dsv_->image->aspects & VK_IMAGE_ASPECT_STENCIL_BIT) {
            dsv_mask |= 1u << 18;
            if (!(active_dsv_flags_ & kDsvFlagReadOnlyStencil))
                dsv_mask |= 1u << 19;
        }
    }
    alias_targets_ = rt_placed | (rt_placed << 9) | dsv_mask;
    alias_seen_ = 0;
}

void Translator::apply_pso_dynamic_state() {
    if (!info_.dyn)
        return;
    PipelineDynamicState d = *info_.dyn;
    if (st_.has_dsv) {
        const uint32_t dsv_flags = st_.dsv.flags & kDsvFlagMask;
        if (dsv_flags & kDsvFlagReadOnlyDepth)
            d.depth_write_enable = false;
        if (dsv_flags & kDsvFlagReadOnlyStencil) {
            d.stencil_write_mask = 0u;
            d.front_fail = d.front_pass = d.front_depth_fail = VK_STENCIL_OP_KEEP;
            d.back_fail = d.back_pass = d.back_depth_fail = VK_STENCIL_OP_KEEP;
        }
    }
    const bool first = !pso_dyn_valid_;
    const PipelineDynamicState& b = bound_dyn_;
    if (!first) {
        // Elide redundant vkCmdSet* calls for dynamic sub-fields that Vulkan ignores while their enabling toggle is
        // false (keeping `b` equal to the exact last value sent to Vulkan so re-enabling always re-emits on change).
        // Never overwrite `depth_write_enable`, and preserve read-only stencil DSV overrides for VVL attachment checks.
        if (!d.depth_bias_enable) {
            d.depth_bias_constant = b.depth_bias_constant;
            d.depth_bias_clamp = b.depth_bias_clamp;
            d.depth_bias_slope = b.depth_bias_slope;
        }
        if (!d.depth_test_enable)
            d.depth_compare_op = b.depth_compare_op;
        if (!d.stencil_test_enable) {
            d.front_compare = b.front_compare;
            d.back_compare = b.back_compare;
            d.stencil_compare_mask = b.stencil_compare_mask;
            if (!(st_.has_dsv && (st_.dsv.flags & kDsvFlagReadOnlyStencil))) {
                d.front_fail = b.front_fail;
                d.front_pass = b.front_pass;
                d.front_depth_fail = b.front_depth_fail;
                d.back_fail = b.back_fail;
                d.back_pass = b.back_pass;
                d.back_depth_fail = b.back_depth_fail;
                d.stencil_write_mask = b.stencil_write_mask;
            }
        }
        if (d.stencil_test_enable && (deferred_dyn_dirty_ & kDeferredStencil))
            st_.dirty |= kDirtyStencil;
        if (d.depth_bounds_test_enable && (deferred_dyn_dirty_ & kDeferredDepthBounds))
            st_.dirty |= kDirtyDepthBounds;
        if (d == b)
            return;
    } else {
        if (d.stencil_test_enable && (deferred_dyn_dirty_ & kDeferredStencil))
            st_.dirty |= kDirtyStencil;
        if (d.depth_bounds_test_enable && (deferred_dyn_dirty_ & kDeferredDepthBounds))
            st_.dirty |= kDirtyDepthBounds;
    }
    flush_indirect_draw_run_if_active();
    uint64_t emitted = 0;
    auto emit_pso_dyn = [&](VkCommandBuffer target) {
        if (first) {
            vkCmdSetRasterizerDiscardEnable(target, VK_FALSE);
            ++emitted;
        }
        if (first || d.cull_mode != b.cull_mode) {
            vkCmdSetCullMode(target, d.cull_mode);
            ++emitted;
        }
        if (first || d.front_face != b.front_face) {
            vkCmdSetFrontFace(target, d.front_face);
            ++emitted;
        }
        if (first || d.depth_bias_enable != b.depth_bias_enable) {
            vkCmdSetDepthBiasEnable(target, d.depth_bias_enable ? VK_TRUE : VK_FALSE);
            ++emitted;
        }
        if (first || d.depth_bias_constant != b.depth_bias_constant || d.depth_bias_clamp != b.depth_bias_clamp ||
            d.depth_bias_slope != b.depth_bias_slope) {
            if (auto fn = ctx_.cmd_set_depth_bias2()) {
                VkDepthBiasRepresentationInfoEXT rep{VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT};
                rep.depthBiasRepresentation = VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT;
                rep.depthBiasExact = VK_TRUE;
                VkDepthBiasInfoEXT dbi{VK_STRUCTURE_TYPE_DEPTH_BIAS_INFO_EXT, &rep};
                dbi.depthBiasConstantFactor = d.depth_bias_constant;
                dbi.depthBiasClamp = d.depth_bias_clamp;
                dbi.depthBiasSlopeFactor = d.depth_bias_slope;
                fn(target, &dbi);
            } else {
                vkCmdSetDepthBias(target, d.depth_bias_constant, d.depth_bias_clamp, d.depth_bias_slope);
            }
            ++emitted;
        }
        if (first || d.depth_test_enable != b.depth_test_enable) {
            vkCmdSetDepthTestEnable(target, d.depth_test_enable ? VK_TRUE : VK_FALSE);
            ++emitted;
        }
        if (first || d.depth_write_enable != b.depth_write_enable) {
            vkCmdSetDepthWriteEnable(target, d.depth_write_enable ? VK_TRUE : VK_FALSE);
            ++emitted;
        }
        if (first || d.depth_compare_op != b.depth_compare_op) {
            vkCmdSetDepthCompareOp(target, d.depth_compare_op);
            ++emitted;
        }
        if (first || d.depth_bounds_test_enable != b.depth_bounds_test_enable) {
            vkCmdSetDepthBoundsTestEnable(target, d.depth_bounds_test_enable ? VK_TRUE : VK_FALSE);
            ++emitted;
        }
        if (first || d.stencil_test_enable != b.stencil_test_enable) {
            vkCmdSetStencilTestEnable(target, d.stencil_test_enable ? VK_TRUE : VK_FALSE);
            ++emitted;
        }
        const bool front_changed = first || d.front_fail != b.front_fail || d.front_pass != b.front_pass ||
                                   d.front_depth_fail != b.front_depth_fail || d.front_compare != b.front_compare;
        const bool back_changed = first || d.back_fail != b.back_fail || d.back_pass != b.back_pass ||
                                  d.back_depth_fail != b.back_depth_fail || d.back_compare != b.back_compare;
        if (front_changed || back_changed) {
            if (d.front_fail == d.back_fail && d.front_pass == d.back_pass && d.front_depth_fail == d.back_depth_fail &&
                d.front_compare == d.back_compare) {
                vkCmdSetStencilOp(target, VK_STENCIL_FACE_FRONT_AND_BACK, d.front_fail, d.front_pass,
                                  d.front_depth_fail, d.front_compare);
                ++emitted;
            } else {
                if (front_changed) {
                    vkCmdSetStencilOp(target, VK_STENCIL_FACE_FRONT_BIT, d.front_fail, d.front_pass, d.front_depth_fail,
                                      d.front_compare);
                    ++emitted;
                }
                if (back_changed) {
                    vkCmdSetStencilOp(target, VK_STENCIL_FACE_BACK_BIT, d.back_fail, d.back_pass, d.back_depth_fail,
                                      d.back_compare);
                    ++emitted;
                }
            }
        }
        if (first || d.stencil_compare_mask != b.stencil_compare_mask) {
            vkCmdSetStencilCompareMask(target, VK_STENCIL_FACE_FRONT_AND_BACK, d.stencil_compare_mask);
            ++emitted;
        }
        if (first || d.stencil_write_mask != b.stencil_write_mask) {
            vkCmdSetStencilWriteMask(target, VK_STENCIL_FACE_FRONT_AND_BACK, d.stencil_write_mask);
            ++emitted;
        }
    };
    record_cmd(emit_pso_dyn);
    stats_.dyn_state_cmds += emitted;
    bound_dyn_ = d;
    pso_dyn_valid_ = true;
}

void Translator::apply_fo_dynamic_state() {
    if (!info_.fo_dyn) {
        active_fo_uses_const_blend_ = true;
        if (deferred_dyn_dirty_ & kDeferredBlend)
            st_.dirty |= kDirtyBlend;
        return;
    }
    FoDynamicState d = *info_.fo_dyn;
    // Only bound non-null color attachments in the active dynamic rendering pass are checked by Vulkan / VVL
    // (VUID-vkCmdDraw*-firstAttachment-07476/07478 and VUID-vkCmdDraw*-None-10862); depth-only passes
    // (active_rtv_count_ == 0) need zero per-attachment color blend/mask commands.
    uint32_t emit_count = 0;
    for (uint32_t i = 0; i < active_rtv_count_ && i < 8u; ++i) {
        if (active_rtvs_[i])
            emit_count = i + 1u;
    }
    d.color_count = emit_count;
    auto is_const_blend_factor = [](VkBlendFactor f) noexcept {
        return f == VK_BLEND_FACTOR_CONSTANT_COLOR || f == VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR ||
               f == VK_BLEND_FACTOR_CONSTANT_ALPHA || f == VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
    };
    bool uses_const_blend = false;
    // Enforce VUID-vkCmdDraw*-blendEnable-04727 and VUID-vkCmdDraw*-None-09116 against the live bound RTV formats too.
    for (uint32_t i = 0; i < emit_count; ++i) {
        if (active_rtvs_[i]) {
            const VkFormat live_fmt = active_rtvs_[i]->key.format;
            if (d.blend_enable[i] && !ctx_.format_supports_blend(live_fmt)) {
                d.blend_enable[i] = VK_FALSE;
                d.blend_equation[i] = {VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD,
                                       VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD};
            }
            if (live_fmt == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32) {
                const VkColorComponentFlags m = d.color_write_mask[i] & 0xFu;
                if (m != 0u && m != 0xFu)
                    stop_close("partial colorWriteMask (0x%x) on native VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 RTV",
                               unsigned(m));
            }
            if (d.blend_enable[i]) {
                const auto& eq = d.blend_equation[i];
                if (is_const_blend_factor(eq.srcColorBlendFactor) || is_const_blend_factor(eq.dstColorBlendFactor) ||
                    is_const_blend_factor(eq.srcAlphaBlendFactor) || is_const_blend_factor(eq.dstAlphaBlendFactor))
                    uses_const_blend = true;
            }
        }
    }
    active_fo_uses_const_blend_ = uses_const_blend;
    if (uses_const_blend && (deferred_dyn_dirty_ & kDeferredBlend))
        st_.dirty |= kDirtyBlend;
    // GDK-GFX-01: when OMSetSampleMaskX selects the quad-sample-mask variant, dynamic sampleMask must be 0xFFFFFFFF
    // so the fragment shader can enable samples per 2x2 pixel independently of the PSO's static sample mask.
    if (ctx_.eds3_sample_mask() && needs_quad_sample_mask())
        d.sample_mask = 0xFFFFFFFFu;

    const bool first = !fo_dyn_valid_;
    const FoDynamicState& b = bound_fo_;
    const bool set_a2c = first || d.alpha_to_coverage != b.alpha_to_coverage;
    const bool set_logic_en = first || d.logic_op_enable != b.logic_op_enable;
    const bool set_logic_op = ctx_.eds2_logic_op() && (first || (d.logic_op_enable && d.logic_op != b.logic_op));
    const bool set_sample_mask =
        ctx_.eds3_sample_mask() && (first || d.samples != b.samples || d.sample_mask != b.sample_mask);

    bool set_blend_en = false;
    bool set_blend_eq = false;
    bool set_write_mask = false;
    for (uint32_t i = 0; i < emit_count && !(set_blend_en && set_blend_eq && set_write_mask); ++i) {
        if (!active_rtvs_[i])
            continue;
        if (!set_blend_en && (i >= fo_blend_en_count_ || d.blend_enable[i] != b.blend_enable[i]))
            set_blend_en = true;
        if (!set_write_mask && (i >= fo_write_mask_count_ || d.color_write_mask[i] != b.color_write_mask[i]))
            set_write_mask = true;
        if (!set_blend_eq && d.blend_enable[i]) {
            if (i >= fo_blend_eq_count_) {
                set_blend_eq = true;
            } else {
                const auto& a = d.blend_equation[i];
                const auto& c = b.blend_equation[i];
                if (a.srcColorBlendFactor != c.srcColorBlendFactor || a.dstColorBlendFactor != c.dstColorBlendFactor ||
                    a.colorBlendOp != c.colorBlendOp || a.srcAlphaBlendFactor != c.srcAlphaBlendFactor ||
                    a.dstAlphaBlendFactor != c.dstAlphaBlendFactor || a.alphaBlendOp != c.alphaBlendOp)
                    set_blend_eq = true;
            }
        }
    }

    if (!set_a2c && !set_logic_en && !set_logic_op && !set_sample_mask && !set_blend_en && !set_blend_eq &&
        !set_write_mask)
        return;

    flush_indirect_draw_run_if_active();
    uint64_t emitted = 0;
    auto emit_fo_dyn = [&](VkCommandBuffer target) {
        if (set_a2c) {
            ctx_.cmd_set_alpha_to_coverage_enable()(target, d.alpha_to_coverage ? VK_TRUE : VK_FALSE);
            ++emitted;
        }
        if (set_logic_en) {
            ctx_.cmd_set_logic_op_enable()(target, d.logic_op_enable ? VK_TRUE : VK_FALSE);
            ++emitted;
        }
        if (set_logic_op) {
            ctx_.cmd_set_logic_op()(target, d.logic_op);
            ++emitted;
        }
        if (set_sample_mask) {
            const VkSampleMask masks[2] = {d.sample_mask, d.sample_mask};
            ctx_.cmd_set_sample_mask()(target, d.samples, masks);
            ++emitted;
        }
        // Vulkan VUID requires attachmentCount > 0 on all three per-attachment EDS3 setters.
        if (emit_count > 0) {
            if (set_blend_en) {
                ctx_.cmd_set_color_blend_enable()(target, 0u, emit_count, d.blend_enable);
                ++emitted;
            }
            if (set_blend_eq) {
                ctx_.cmd_set_color_blend_equation()(target, 0u, emit_count, d.blend_equation);
                ++emitted;
            }
            if (set_write_mask) {
                ctx_.cmd_set_color_write_mask()(target, 0u, emit_count, d.color_write_mask);
                ++emitted;
            }
        }
    };
    record_cmd(emit_fo_dyn);
    stats_.dyn_state_cmds += emitted;

    if (set_a2c)
        bound_fo_.alpha_to_coverage = d.alpha_to_coverage;
    if (set_logic_en)
        bound_fo_.logic_op_enable = d.logic_op_enable;
    if (set_logic_op)
        bound_fo_.logic_op = d.logic_op;
    if (set_sample_mask) {
        bound_fo_.samples = d.samples;
        bound_fo_.sample_mask = d.sample_mask;
    }
    if (emit_count > 0) {
        if (set_blend_en) {
            for (uint32_t i = 0; i < emit_count; ++i)
                bound_fo_.blend_enable[i] = d.blend_enable[i];
            fo_blend_en_count_ = std::max<uint8_t>(fo_blend_en_count_, uint8_t(emit_count));
        }
        if (set_blend_eq) {
            for (uint32_t i = 0; i < emit_count; ++i)
                bound_fo_.blend_equation[i] = d.blend_equation[i];
            fo_blend_eq_count_ = std::max<uint8_t>(fo_blend_eq_count_, uint8_t(emit_count));
        }
        if (set_write_mask) {
            for (uint32_t i = 0; i < emit_count; ++i)
                bound_fo_.color_write_mask[i] = d.color_write_mask[i];
            fo_write_mask_count_ = std::max<uint8_t>(fo_write_mask_count_, uint8_t(emit_count));
        }
    }
    fo_dyn_valid_ = true;
}

// D3D12 RSSetShadingRate as Vulkan's pipeline fragment size (vrs() only; every game graphics pipeline declares it
// dynamic). D3D12_SHADING_RATE and Vulkan's attachment texel encode a size alike: log2(width) << 2 | log2(height).
// Combiner 0 meets the primitive's rate and combiner 1 the shading-rate image's; the translator writes no
// PrimitiveShadingRateKHR and binds no shading-rate attachment, so both other operands are 1x1 and the combiners fold
// here: OVERRIDE and MIN give 1x1, PASSTHROUGH, MAX and SUM keep the rate. The combined size is always one of 1x1,
// 1x2, 2x1, 2x2, 2x4, 4x2, 4x4; a device without that size clamps it to a supported one (the Vulkan specification's
// fragment-shading-rate clamp). The quad-sample-mask variant demotes per pixel by its 2x2 lane, so it shades at 1x1.
void Translator::apply_shading_rate() {
    uint32_t rate = st_.shading_rate[0];
    for (uint32_t i = 1; i <= 2; ++i)
        if (st_.shading_rate[i] == 1 /* OVERRIDE */ || st_.shading_rate[i] == 2 /* MIN */)
            rate = 0;
    if (needs_quad_sample_mask())
        rate = 0;
    if (rate == applied_shading_rate_)
        return;
    flush_indirect_draw_run_if_active();
    const VkExtent2D size{1u << (rate >> 2), 1u << (rate & 3u)};
    const VkFragmentShadingRateCombinerOpKHR keep[2] = {VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR,
                                                        VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR};
    record_cmd(ctx_.cmd_set_fragment_shading_rate(), &size, keep);
    ++stats_.dyn_state_cmds;
    applied_shading_rate_ = rate;
}

void Translator::apply_draw_state(const CmdDraw* c, const DrawTopology& t, bool indexed) {
    uint32_t dirty = st_.dirty;
    if (__builtin_expect(dirty & (kDirtyViewport | kDirtyScissor), 0))
        apply_viewport_scissor(c, dirty);
    if (dirty & kDirtyPsoDyn) {
        apply_pso_dynamic_state();
        if (ctx_.eds3_fo_dynamic())
            apply_fo_dynamic_state();
        dirty |= st_.dirty;
    }
    if (dirty & kDirtyBlend) {
        if (blend_const_valid_ && std::memcmp(st_.blend_factor, bound_blend_factor_, 16) == 0) {
            deferred_dyn_dirty_ &= uint8_t(~kDeferredBlend);
        } else if (ctx_.eds3_fo_dynamic() && info_.fo_dyn && !active_fo_uses_const_blend_) {
            deferred_dyn_dirty_ |= kDeferredBlend;
        } else {
            flush_indirect_draw_run_if_active();
            record_cmd(vkCmdSetBlendConstants, st_.blend_factor);
            std::memcpy(bound_blend_factor_, st_.blend_factor, 16);
            blend_const_valid_ = true;
            deferred_dyn_dirty_ &= uint8_t(~kDeferredBlend);
            ++stats_.dyn_state_cmds;
        }
    }
    if (dirty & kDirtyStencil) {
        if (stencil_ref_valid_ && st_.stencil_ref == bound_stencil_ref_) {
            deferred_dyn_dirty_ &= uint8_t(~kDeferredStencil);
        } else if (pso_dyn_valid_ && !bound_dyn_.stencil_test_enable) {
            deferred_dyn_dirty_ |= kDeferredStencil;
        } else {
            flush_indirect_draw_run_if_active();
            record_cmd(vkCmdSetStencilReference, VK_STENCIL_FACE_FRONT_AND_BACK, st_.stencil_ref);
            bound_stencil_ref_ = st_.stencil_ref;
            stencil_ref_valid_ = true;
            deferred_dyn_dirty_ &= uint8_t(~kDeferredStencil);
            ++stats_.dyn_state_cmds;
        }
    }
    if (dirty & kDirtyDepthBounds) {
        if (depth_bounds_valid_ && st_.depth_bounds[0] == bound_depth_bounds_[0] &&
            st_.depth_bounds[1] == bound_depth_bounds_[1]) {
            deferred_dyn_dirty_ &= uint8_t(~kDeferredDepthBounds);
        } else if (pso_dyn_valid_ && !bound_dyn_.depth_bounds_test_enable) {
            deferred_dyn_dirty_ |= kDeferredDepthBounds;
        } else {
            flush_indirect_draw_run_if_active();
            record_cmd(vkCmdSetDepthBounds, st_.depth_bounds[0], st_.depth_bounds[1]);
            bound_depth_bounds_[0] = st_.depth_bounds[0];
            bound_depth_bounds_[1] = st_.depth_bounds[1];
            depth_bounds_valid_ = true;
            deferred_dyn_dirty_ &= uint8_t(~kDeferredDepthBounds);
            ++stats_.dyn_state_cmds;
        }
    }
    if (dirty & kDirtyTopology) {
        if (!topology_valid_ || t.vk != bound_topology_) {
            flush_indirect_draw_run_if_active();
            record_cmd(vkCmdSetPrimitiveTopology, t.vk);
            bound_topology_ = t.vk;
            topology_valid_ = true;
            ++stats_.dyn_state_cmds;
        }
    }
    if (((dirty & kDirtyShadingRate) || ((dirty & kDirtyPsoDyn) && st_.sample_mask_overridden)) && ctx_.vrs())
        apply_shading_rate();
    const uint32_t want = info_.vertex_bindings;
    if (const uint32_t to_bind = want & ~valid_vbs_; to_bind) {
        if (__builtin_expect((to_bind & (to_bind - 1)) == 0, 1)) {
            const uint32_t slot = uint32_t(__builtin_ctz(to_bind));
            VkBuffer buf;
            VkDeviceSize off, size, stride;
            fill_vertex_binding(slot, buf, off, size, stride);
            const bool same = (bound_vb_valid_mask_ & (1u << slot)) != 0u && bound_vb_[slot].buf == buf &&
                              bound_vb_[slot].off == off && bound_vb_[slot].size == size &&
                              bound_vb_[slot].stride == stride;
            if (!same) {
                flush_indirect_draw_run_if_active();
                record_cmd(vkCmdBindVertexBuffers2, slot, 1, &buf, &off, &size, &stride);
                bound_vb_[slot] = {buf, off, size, stride};
                bound_vb_valid_mask_ |= 1u << slot;
                ++stats_.dyn_state_cmds;
            }
        } else {
            bind_vertex_buffers_multi(to_bind);
        }
        valid_vbs_ |= to_bind;
    }
    if (indexed && (dirty & kDirtyIndexBuffer)) {
        if (!st_.ib_bound || !st_.ib.buffer_location)
            stop_close("indexed draw (list slot %llu) with no index buffer bound (list slot 47)", c->slot);
        const VkIndexType type = st_.ib.format == 0x2a   ? VK_INDEX_TYPE_UINT32
                                 : st_.ib.format == 0x39 ? VK_INDEX_TYPE_UINT16
                                                         : VK_INDEX_TYPE_MAX_ENUM;
        if (type == VK_INDEX_TYPE_MAX_ENUM)
            stop_close("index buffer of DXGI format %llu (only R16_UINT and R32_UINT index)", st_.ib.format);
        const memory::GpuSpan s = cached_span(ib_span_, st_.ib.buffer_location, st_.ib.size_in_bytes);
        if (!ib_valid_ || s.buffer != bound_ib_buf_ || s.offset != bound_ib_off_ ||
            st_.ib.size_in_bytes != bound_ib_size_ || type != bound_ib_type_) {
            flush_indirect_draw_run_if_active();
            record_cmd(vkCmdBindIndexBuffer2, s.buffer, s.offset, st_.ib.size_in_bytes, type);
            bound_ib_buf_ = s.buffer;
            bound_ib_off_ = s.offset;
            bound_ib_size_ = st_.ib.size_in_bytes;
            bound_ib_type_ = type;
            ib_valid_ = true;
            ++stats_.dyn_state_cmds;
        }
    }
    st_.dirty = indexed ? 0 : dirty & kDirtyIndexBuffer;
}

void Translator::flush_pending_indirect_draw() {
    const PendingIndirectDraw p = pending_ind_draw_;
    pending_ind_draw_.kind = PendingIndirectDraw::Kind::None;
    switch (p.kind) {
    case PendingIndirectDraw::Kind::None:
        return;
    case PendingIndirectDraw::Kind::Mesh:
        record_cmd(mesh_indirect_fn_, p.buffer, p.offset, p.count, p.stride);
        return;
    case PendingIndirectDraw::Kind::Draw:
        record_cmd(vkCmdDrawIndirect, p.buffer, p.offset, p.count, p.stride);
        return;
    case PendingIndirectDraw::Kind::DrawIndexed:
        record_cmd(vkCmdDrawIndexedIndirect, p.buffer, p.offset, p.count, p.stride);
        return;
    }
}

void Translator::prepare_graphics_draw_pipeline() {
    // Diagnostic only. Invalidate the host command cache, never the guest state.
    // Heap and argument refreshes are independent. Rebinding may also split an
    // indirect draw run, so a change in output alone doesn't prove stale state.
    if (const uint32_t mask = ctx_.config().diag.draw_reemit; __builtin_expect(mask != 0, 0)) {
        if ((mask & 0x001u) && !rendering_)
            heaps_bound_ = false;
        if (mask & 0x002u)
            bound_graphics_ = VK_NULL_HANDLE;
        if (mask & 0x004u) {
            pso_dyn_valid_ = false;
            st_.dirty |= kDirtyPsoDyn;
        }
        if (mask & 0x008u) {
            fo_dyn_valid_ = false;
            fo_blend_en_count_ = fo_blend_eq_count_ = fo_write_mask_count_ = 0;
            st_.dirty |= kDirtyPsoDyn;
        }
        if (mask & 0x010u) {
            vp_valid_ = sc_valid_ = false;
            st_.dirty |= kDirtyViewport | kDirtyScissor;
        }
        if (mask & 0x020u) {
            topology_valid_ = false;
            st_.dirty |= kDirtyTopology;
        }
        if (mask & 0x040u)
            valid_vbs_ = bound_vb_valid_mask_ = 0;
        if (mask & 0x080u) {
            ib_valid_ = false;
            st_.dirty |= kDirtyIndexBuffer;
        }
        if (mask & 0x100u) {
            blend_const_valid_ = stencil_ref_valid_ = depth_bounds_valid_ = false;
            st_.dirty |= kDirtyBlend | kDirtyStencil | kDirtyDepthBounds;
        }
        if ((mask & 0x200u) && ctx_.vrs()) {
            applied_shading_rate_ = ~0u;
            st_.dirty |= kDirtyShadingRate;
        }
        // Preserve the original report's timing as a separate positive control.
        // Callers now invoke bind_arguments(false) immediately after prepare_graphics_draw_pipeline(),
        // so resetting here refreshes the current draw after descriptor heaps and pipeline are bound.
        if (ctx_.config().diag.late_draw_reset) {
            bind_flags_ |= kBindNoInitial;
            known_push_bytes_ = 0;
            last_pushed_zero_span_addr_ = 0;
            last_pushed_heap_words_valid_ = false;
            last_pushed_quad_sample_mask_ = 0;
            last_pushed_quad_sample_mask_valid_ = false;
        }
    }
    if (__builtin_expect(!heaps_bound_, 0))
        bind_descriptor_heaps();
    const bool stable_packet_pipeline = __builtin_expect(capturing_, 0) &&
                                        ctx_.frame_capture().config().dispatch_packet &&
                                        bool(pipeline_graphics_packet(st_.pso));
    const VkPipeline pipe = select_effective_pipeline(false, info_.pipeline, !stable_packet_pipeline);
    bind_guest_pipeline(false, pipe);
}

uint32_t Translator::begin_graphics_packet(const DrawTopology& topology, GraphicsPacketCapture::Launch launch,
                                           std::array<uint32_t, 5> args, const FrameCaptureIndirectArgs* indirect,
                                           const FrameCaptureIndirectArgs* count) {
    auto& cap = ctx_.frame_capture();
    if (!cap.config().dispatch_packet)
        return UINT32_MAX;
    const auto pipeline = pipeline_graphics_packet(st_.pso);
    if (!pipeline)
        return UINT32_MAX;
    const auto index = cap.start_graphics_packet(*rec_, capture_frame_, pipeline_profile_info(st_.pso),
                                                 diag_op_idx_ - 1, pipeline, launch);
    if (index == UINT32_MAX)
        return index;
    end_rendering();
    bool unbounded = false, directly_indexed = false;
    const auto slots = pipeline_graphics_uav_slots(st_.pso, unbounded, directly_indexed);
    cap.record_graphics_packet_pre(*rec_, cmd_, index, binder_, &slots, indirect, count);
    auto& packet = rec_->capture->ops[index].packet;
    if (!packet)
        return UINT32_MAX;
    auto& g = *packet->graphics;
    g.args = args;
    static_assert(sizeof(g.push) == kPushDataBytes);
    std::memcpy(g.push.data(), binder_->push_block_data(false), sizeof(g.push));
    g.topology = topology.vk;
    g.bindings = pipeline->bindings;
    g.raster = pipeline->raster;
    std::ranges::copy(st_.blend_factor, g.blend_constants.begin());
    for (uint32_t i = 0; i < st_.viewport_count; ++i)
        g.viewports.push_back(vk_viewport(st_.viewports[i]));
    for (uint32_t i = 0; i < st_.scissor_count; ++i)
        g.scissors.push_back(vk_scissor(st_.scissors[i]));
    if (needs_quad_sample_mask())
        packet->missing_reasons.push_back("graphics:dynamic_quad_sample_mask");
    else if (uint64_t trace_addr = 0; const VkPipeline trace = bind_packet_trace(index, &trace_addr)) {
        bind_guest_pipeline(false, trace);
        bind_flags_ |= kBindNoInitial;
        bind_arguments(false);
        push_packet_trace(trace_addr);
    }
    if (packet->trace.probe) {
        graphics_packet_ = index;
        return index;
    }
    auto copy_buffer = [&](const std::string& name, const char* source, uint32_t slot, VkBuffer buffer, uint64_t offset,
                           uint64_t bytes, uint64_t guest, uint64_t device, uint32_t stride) {
        auto& b = packet->buffers.emplace_back();
        b.name = name;
        b.source = source;
        b.access = source;
        b.slot_index = slot;
        b.bytes = bytes;
        b.guest_va = guest;
        b.device_va = device;
        b.vk_source = buffer;
        b.vk_offset = offset;
        b.stride = stride;
        cap.packet_copy_buffer(*packet, cmd_, b);
    };
    for (auto& binding : g.bindings) {
        VkBuffer buffer;
        VkDeviceSize off, bytes, stride;
        fill_vertex_binding(binding.binding, buffer, off, bytes, stride);
        binding.stride = uint32_t(stride);
        g.vertex_slots.push_back(binding.binding);
        const auto guest = (binding.binding < 32u && (st_.vbs_set_mask & (1u << binding.binding)) != 0u)
                               ? st_.vbs[binding.binding].buffer_location
                               : 0ull;
        copy_buffer("vb_" + std::to_string(binding.binding), "vertex", binding.binding, buffer, off, buffer ? bytes : 0,
                    guest, 0, binding.stride);
    }
    using Launch = GraphicsPacketCapture::Launch;
    if (launch == Launch::Indexed || launch == Launch::IndexedIndirect) {
        const auto span = cached_span(ib_span_, st_.ib.buffer_location, st_.ib.size_in_bytes);
        g.has_index = true;
        g.index_type = st_.ib.format == 0x2a ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16;
        copy_buffer("index", "index", 0, span.buffer, span.offset, st_.ib.size_in_bytes, st_.ib.buffer_location,
                    span.device_address, 0);
    }
    graphics_packet_ = index;
    return index;
}

void Translator::capture_rendering_attachments(const VkRenderingInfo& ri, ImageView* const* rtvs, ImageView* dsv) {
    auto& packet = *rec_->capture->ops[graphics_packet_].packet;
    auto& g = *packet.graphics;
    g.area = ri.renderArea;
    g.layers = ri.layerCount;
    g.colors.resize(ri.colorAttachmentCount);
    auto& cap = ctx_.frame_capture();
    for (uint32_t i = 0; i < ri.colorAttachmentCount; ++i)
        cap.packet_copy_attachment(packet, cmd_, rtvs[i], VK_IMAGE_ASPECT_COLOR_BIT, ri.pColorAttachments[i],
                                   ("rt_" + std::to_string(i)).c_str(), g.colors[i]);
    if (ri.pDepthAttachment)
        cap.packet_copy_attachment(packet, cmd_, dsv, VK_IMAGE_ASPECT_DEPTH_BIT, *ri.pDepthAttachment, "depth",
                                   g.depth);
    if (ri.pStencilAttachment)
        cap.packet_copy_attachment(packet, cmd_, dsv, VK_IMAGE_ASPECT_STENCIL_BIT, *ri.pStencilAttachment, "stencil",
                                   g.stencil);
}

void Translator::end_graphics_packet(uint32_t index) {
    auto& g = *rec_->capture->ops[index].packet->graphics;
    const auto& d = bound_dyn_;
    g.raster.cullMode = d.cull_mode;
    g.raster.frontFace = d.front_face;
    g.raster.rasterizerDiscardEnable = false;
    g.raster.depthBiasEnable = d.depth_bias_enable;
    g.raster.depthBiasConstantFactor = d.depth_bias_constant;
    g.raster.depthBiasClamp = d.depth_bias_clamp;
    g.raster.depthBiasSlopeFactor = d.depth_bias_slope;
    auto& ds = g.depth_stencil;
    ds.depthTestEnable = d.depth_test_enable;
    ds.depthWriteEnable = d.depth_write_enable;
    ds.depthCompareOp = d.depth_compare_op;
    ds.depthBoundsTestEnable = d.depth_bounds_test_enable;
    ds.stencilTestEnable = d.stencil_test_enable;
    ds.front = {d.front_fail,           d.front_pass,         d.front_depth_fail, d.front_compare,
                d.stencil_compare_mask, d.stencil_write_mask, st_.stencil_ref};
    ds.back = {d.back_fail,          d.back_pass,    d.back_depth_fail, d.back_compare, d.stencil_compare_mask,
               d.stencil_write_mask, st_.stencil_ref};
    ds.minDepthBounds = st_.depth_bounds[0];
    ds.maxDepthBounds = st_.depth_bounds[1];
    if (ctx_.vrs() && applied_shading_rate_ != ~0u)
        g.fragment_size = {1u << (applied_shading_rate_ >> 2), 1u << (applied_shading_rate_ & 3)};
    graphics_packet_ = UINT32_MAX;
    end_rendering();
    ctx_.frame_capture().record_graphics_packet_post(*rec_, cmd_, index);
}

void Translator::draw(const CmdDraw* c, bool indexed) {
    refresh_graphics_draw_info(); // before binding: a native-v1 pipeline's root views take another form
    if (__builtin_expect(st_.topology != topology_checked_, 0)) {
        topology_ = check_topology(c);
        topology_checked_ = st_.topology;
    }
    const DrawTopology& t = topology_;
    if (__builtin_expect(!info_.pipeline || !info_.topology_type, 0))
        needs_program(c, indexed ? "DrawIndexedInstanced" : "DrawInstanced");
    prepare_graphics_binder();
    if (const uint64_t keys = uint64_t(info_.root_key) << 32 | binder_->bound_key(false);
        __builtin_expect(keys != key_checked_, 0)) {
        require_root_key(info_.root_key, binder_->bound_key(false), c->slot);
        key_checked_ = keys;
    }
    record_graphics_uav_writes();
    prepare_graphics_draw_pipeline();
    bind_arguments(false);
    record_pool_desc_scan(false, indexed ? "DrawIndexed" : "Draw");
    VkQueryPool prof_qp = VK_NULL_HANDLE;
    uint32_t prof_q = 0;
    if (__builtin_expect(profiling_, 0)) {
        auto [qp, q] = profile_alloc_pair();
        prof_qp = qp;
        prof_q = q;
    }
    const uint32_t packet = capturing_ ? begin_graphics_packet(t,
                                                               indexed ? GraphicsPacketCapture::Launch::Indexed
                                                                       : GraphicsPacketCapture::Launch::Draw,
                                                               {c->a, c->b, c->c, c->d, c->e})
                                       : UINT32_MAX;
    if (!rendering_ || st_.targets_changed) {
        begin_rendering(c);
        if (__builtin_expect(bound_graphics_ == VK_NULL_HANDLE, 0)) {
            prepare_graphics_draw_pipeline();
            bind_arguments(false);
        }
    }
    if (const uint32_t todo = (alias_targets_ & info_.alias_rw_mask) & ~alias_seen_; __builtin_expect(todo != 0, 0))
        alias_draw(todo);
    if (st_.dirty || (info_.vertex_bindings & ~valid_vbs_))
        apply_draw_state(c, t, indexed);
    flush_indirect_draw_run_if_active();
    flush_deferred_queries_in_rendering();
    if (__builtin_expect(prof_qp != VK_NULL_HANDLE, 0)) {
        const uint32_t idx = prof_q % Recording::kProfileTsPerPool;
        record_cmd(vkCmdWriteTimestamp2, kProfileStamp, prof_qp, idx);
        if (indexed)
            record_cmd(vkCmdDrawIndexed, c->a, c->b, c->c, int32_t(c->d), c->e);
        else
            record_cmd(vkCmdDraw, c->a, c->b, c->c, c->d);
        record_cmd(vkCmdWriteTimestamp2, kProfileStamp, prof_qp, idx + 1);
        const PipelineProfileInfo pi = pipeline_profile_info(st_.pso);
        rec_->profile_ops.push_back({uint8_t(indexed ? 3 : 2),
                                     uint8_t(active_rtv_count_),
                                     uint8_t(active_dsv_ != nullptr),
                                     0,
                                     c->a,
                                     c->b,
                                     c->c,
                                     0,
                                     0,
                                     0,
                                     active_ext_.width,
                                     active_ext_.height,
                                     pi.pso_hash,
                                     {pi.stage_hash[0], pi.stage_hash[1], pi.stage_hash[2]},
                                     prof_q,
                                     prof_q + 1,
                                     UINT32_MAX,
                                     cur_pass_id_});
    } else if (indexed) {
        record_cmd(vkCmdDrawIndexed, c->a, c->b, c->c, int32_t(c->d), c->e);
    } else {
        record_cmd(vkCmdDraw, c->a, c->b, c->c, c->d);
    }
    Image* const depth_written_img =
        (dsv_depth_writable(active_dsv_, active_dsv_flags_) && (!info_.dyn || info_.dyn->depth_write_enable))
            ? active_dsv_->image
            : nullptr;
    if (__builtin_expect(census_cur_ >= 0, 0)) // gate 69: the census depth write
        census_depth(depth_written_img);
    if (active_dsv_ && dsv_any_writable(active_dsv_, active_dsv_flags_)) // gate 79: attachment tracking
        Recording::p3_note(rec_->p3_ds_written, reinterpret_cast<uint64_t>(active_dsv_->image->image));
    for (uint32_t i = 0; i < active_rtv_count_ && i < 8; ++i)
        if (active_rtvs_[i])
            Recording::p3_note(rec_->p3_rt_images, reinterpret_cast<uint64_t>(active_rtvs_[i]->image->image));
    const bool dsv_writes = dsv_any_writable(active_dsv_, active_dsv_flags_);
    const bool has_rtv = active_rtv_count_ != 0;
    const bool has_dsv = active_dsv_ != nullptr;
    if (__builtin_expect(capturing_, 0)) {
        note_capture_draw(SurveyOpKind::Draw, c->a, c->b, 1u);
        if (watch_this_draw_)
            end_rendering();
    }
    ++stats_.draws;
    if (depth_written_img)
        invalidate_twin_depth_seed(depth_written_img);
    unbarriered_prods_ |= kProdGfxShader | (has_rtv ? kProdColorAtt : 0) | (dsv_writes ? kProdDepthAtt : 0);
    if (__builtin_expect(RuntimeInvariants::enabled(), 0)) {
        inv_note_consumer_cold(false, true, has_dsv, false);
        inv_seg_meta_.wrote_storage = true;
        if (dsv_writes)
            inv_seg_meta_.wrote_depth = true;
    }
    if (__builtin_expect(packet != UINT32_MAX, 0))
        end_graphics_packet(packet);
    note_work(false);
}

void Translator::draw_mesh_indirect(const CmdExecuteIndirect* c, uint32_t stride, const PreResolvedIndirectSpans* pre) {
    CmdDraw at{}; // the list slot, for the messages of the checks this shares with draws
    at.slot = 61;
    if (!mesh_indirect_fn_)
        mesh_indirect_fn_ = reinterpret_cast<PFN_vkCmdDrawMeshTasksIndirectEXT>(
            vkGetDeviceProcAddr(ctx_.device(), "vkCmdDrawMeshTasksIndirectEXT"));
    if (!mesh_indirect_fn_)
        stop_close("ExecuteIndirect (list slot 61) of mesh dispatches, and this device lacks VK_EXT_mesh_shader");
    if (c->count_address)
        stop_close("ExecuteIndirect (list slot 61) of mesh dispatches with a count buffer (the game passes none: "
                   "q66), which is not built");
    if (stride < 12)
        stop_close("a signature of mesh dispatches with a %llu-byte stride (three group counts take 12)", stride);
    if ((stride & 3u) != 0u)
        stop_close("a signature of mesh dispatches with an unaligned %llu-byte stride (must be 4-byte aligned)",
                   stride);
    if ((c->arg_address & 3u) != 0u)
        stop_close("ExecuteIndirect (list slot 61) of mesh dispatches with unaligned argument address 0x%llx",
                   c->arg_address);
    if (c->max_count > ctx_.max_draw_indirect_count())
        stop_close("ExecuteIndirect (list slot 61) of mesh dispatches with max_count %llu exceeding "
                   "maxDrawIndirectCount (%llu)",
                   c->max_count, ctx_.max_draw_indirect_count());
    // Vulkan forbids a mesh draw inside a pipeline-statistics query (its vertex and primitive counters).
    if (statistics_queries_)
        stop_close("ExecuteIndirect (list slot 61) of mesh dispatches inside a pipeline-statistics query, which "
                   "Vulkan cannot count");
    refresh_graphics_draw_info(); // before binding: a native-v1 pipeline's root views take another form
    if (!info_.pipeline)
        needs_program(&at, "ExecuteIndirect of mesh dispatches");
    if (!info_.mesh)
        stop_loudly(("ExecuteIndirect (list slot 61) of mesh dispatches under pipeline " + describe_pipeline(st_.pso) +
                     ", which has no mesh program")
                        .c_str(),
                    0);
    if (!c->max_count)
        return;
    if (uint64_t(c->max_count - 1u) > (UINT64_MAX - 12ull) / uint64_t(stride))
        stop_close("ExecuteIndirect (list slot 61) of mesh dispatches overflows argument span (max_count=%llu "
                   "stride=%llu)",
                   c->max_count, stride);
    // The argument records: game memory, usually written by a culling or meshlet-tessellation dispatch earlier in the
    // frame. Announced as a view (for video memory the event that binds it) and resolved, cached per Close for
    // non-video spans (GFX-B11).
    const uint64_t span = uint64_t(stride) * (c->max_count - 1) + 12;
    const memory::GpuSpan args =
        resolve_indirect_checked(ind_span_, c->arg_address, span, false, "ExecuteIndirect(Mesh)",
                                 pre ? pre->match_arg(c->arg_address, span) : nullptr);
    if ((args.device_address & 3u) != 0u)
        stop_close("ExecuteIndirect (list slot 61) of mesh dispatches resolved unaligned device address 0x%llx",
                   args.device_address);
    if (c->max_count == 1u && !c->count_address &&
        try_hold_mesh_draw(&at, /*is_indirect=*/true, 0u, 0u, 0u, args.buffer, args.offset, stride)) {
        Image* const depth_written_img =
            (dsv_depth_writable(active_dsv_, active_dsv_flags_) && (!info_.dyn || info_.dyn->depth_write_enable))
                ? active_dsv_->image
                : nullptr;
    if (__builtin_expect(census_cur_ >= 0, 0)) // gate 69: the census depth write
        census_depth(depth_written_img);
    if (active_dsv_ && dsv_any_writable(active_dsv_, active_dsv_flags_)) // gate 79: attachment tracking
        Recording::p3_note(rec_->p3_ds_written, reinterpret_cast<uint64_t>(active_dsv_->image->image));
    for (uint32_t i = 0; i < active_rtv_count_ && i < 8; ++i)
        if (active_rtvs_[i])
            Recording::p3_note(rec_->p3_rt_images, reinterpret_cast<uint64_t>(active_rtvs_[i]->image->image));
        const bool dsv_writes = dsv_any_writable(active_dsv_, active_dsv_flags_);
        const bool has_rtv = active_rtv_count_ != 0;
        const bool has_dsv = active_dsv_ != nullptr;
        ++stats_.draws;
        note_indirect_read(c->arg_address, args, span);
        if (depth_written_img)
            invalidate_twin_depth_seed(depth_written_img);
        unbarriered_prods_ |= kProdGfxShader | (has_rtv ? kProdColorAtt : 0) | (dsv_writes ? kProdDepthAtt : 0);
        if (__builtin_expect(RuntimeInvariants::enabled(), 0)) {
            inv_note_consumer_cold(false, true, has_dsv, true);
            inv_seg_meta_.wrote_storage = true;
            if (dsv_writes)
                inv_seg_meta_.wrote_depth = true;
        }
        note_work(false);
        return;
    }
    flush_ms_run_if_active();
    prepare_graphics_binder();
    if (__builtin_expect(zc_fd_fire_, 0)) // gate 42: an armed first-draw position's prologue, after prepare_work_op
        zc_first_draw_prologue();
    // perf-frametime: split geometry (GFX_SPLIT_GEOMETRY): cut the segment before the stretch's first draw binds.
    const bool zerocut = __builtin_expect(info_.split != nullptr, 0) && split_zerocut_mode();
    bool split_draw = zerocut ? zc_draw(c, stride)
                              : __builtin_expect(info_.split != nullptr, 0) && split_eligible(c, stride);
    if (split_draw && !zerocut) {
        split_open_stretch();
        if (split_cut_only_mode()) // GFX_SPLIT_CUT_ONLY: the cut alone, the draw stays whole
            split_draw = false;
    }
    if (const uint64_t keys = uint64_t(info_.root_key) << 32 | binder_->bound_key(false); keys != key_checked_) {
        require_root_key(info_.root_key, binder_->bound_key(false), 61);
        key_checked_ = keys;
    }
    record_graphics_uav_writes();
    if (__builtin_expect(capturing_, 0) && !ctx_.frame_capture().config().cull_draws.empty()) {
        const auto pi = pipeline_profile_info(st_.pso);
        if (ctx_.frame_capture().captures_mesh_args(pi)) {
            end_rendering(); // transfer copies are outside dynamic rendering; begin_rendering below resumes the pass
            ctx_.frame_capture().record_mesh_args(
                *rec_, cmd_, capture_frame_, pi,
                {args.buffer, args.offset, c->arg_address, args.device_address, c->max_count, stride},
                diag_op_idx_ - 1);
        }
    }
    VkBuffer ind_buf = args.buffer;
    uint64_t ind_off = args.offset;
    uint64_t ind_bda = args.device_address;
    uint32_t ind_stride = stride;
    if (__builtin_expect(sentinel_on_, 0)) {
        end_rendering();
        if (!heaps_bound_)
            bind_descriptor_heaps();
        const IndirectArgsPrep p = prep_indirect_args(IndirectSentinel::Kind::Mesh, c, stride, args, nullptr, 1u);
        ind_buf = p.buffer;
        ind_off = p.offset;
        ind_bda = p.device_address;
        ind_stride = p.stride;
    }

    // gate 67 (5B stage 1): a split draw whose twin has a native pixel pairing draws through it; its arguments are pushed
    // in native-v1 form (the next draw's bind_arguments switches the binder back), with the heap-words index (byte 176)
    // the native pixel shader reads. No heap-words SSBO: the translated copy-mesh pair, as before.
    bool natpix = split_draw && !sentinel_on_ && info_.split->native_copy &&
                  (info_.split->native_rest || !natpix_rest()) &&
                  natpix_on(rec_->closed_frame);
    if (split_draw) {
        if (__builtin_expect((ctx_.config().diag.draw_reemit & 0x001u) && !rendering_, 0))
            heaps_bound_ = false;
        if (__builtin_expect(ctx_.config().diag.draw_reemit & 0x002u, 0))
            bound_graphics_ = VK_NULL_HANDLE;
        if (__builtin_expect(ctx_.config().diag.late_draw_reset, 0)) {
            bind_flags_ |= kBindNoInitial;
            known_push_bytes_ = 0;
            last_pushed_zero_span_addr_ = 0;
            last_pushed_heap_words_valid_ = false;
            last_pushed_quad_sample_mask_ = 0;
            last_pushed_quad_sample_mask_valid_ = false;
        }
        if (__builtin_expect(!heaps_bound_, 0))
            bind_descriptor_heaps();
        if (natpix) {
            acquire_native_heap_words();
            natpix = native_heap_words_idx_ != 0u && native_heap_words_idx_ != UINT32_MAX;
        }
        bind_guest_pipeline(false, natpix ? info_.split->native_copy : info_.split->copy);
    } else {
        prepare_graphics_draw_pipeline();
    }
    const bool natpix_v1 = natpix && !info_.native_abi && !natpix_v1lean(); // v1lean: no native root form
    if (natpix_v1)
        info_.native_abi = true;
    bind_arguments(false);
    if (natpix_v1)
        info_.native_abi = false;
    if (natpix) {
        if (!natpix_v1 && !info_.native_abi)
            push_native_heap_words();
        natpix_draws().fetch_add(1, std::memory_order_relaxed);
    }
    record_pool_desc_scan(false, "ExecuteIndirect(Mesh)");
    VkQueryPool prof_qp = VK_NULL_HANDLE;
    uint32_t prof_q = 0;
    if (__builtin_expect(profiling_, 0)) {
        auto [qp, q] = profile_alloc_pair();
        prof_qp = qp;
        prof_q = q;
    }
    const FrameCaptureIndirectArgs packet_args{ind_buf, ind_off, c->arg_address, ind_bda, c->max_count, ind_stride};
    const uint32_t packet =
        capturing_ ? begin_graphics_packet(topology_, GraphicsPacketCapture::Launch::MeshIndirect, {}, &packet_args)
                   : UINT32_MAX;
    if (!rendering_ || st_.targets_changed) {
        begin_rendering(&at);
        if (__builtin_expect(bound_graphics_ == VK_NULL_HANDLE, 0)) {
            if (split_draw)
                bind_guest_pipeline(false, natpix ? info_.split->native_copy : info_.split->copy);
            else
                prepare_graphics_draw_pipeline();
            if (natpix_v1)
                info_.native_abi = true;
            bind_arguments(false);
            if (natpix_v1)
                info_.native_abi = false;
            if (natpix && !natpix_v1 && !info_.native_abi)
                push_native_heap_words();
        }
    }
    if (const uint32_t todo = (alias_targets_ & info_.alias_rw_mask) & ~alias_seen_; __builtin_expect(todo != 0, 0))
        alias_draw(todo);
    // The fixed-function state a vertex draw sets too; the input assembler's (topology, vertex and index buffers)
    // stays pending for the next vertex draw.
    constexpr uint32_t kInputAssembly = kDirtyTopology | kDirtyVertexBuffers | kDirtyIndexBuffer;
    const uint32_t input_assembly = st_.dirty & kInputAssembly;
    st_.dirty &= ~kInputAssembly;
    if (st_.dirty || (info_.vertex_bindings & ~valid_vbs_))
        apply_draw_state(&at, topology_, false);
    st_.dirty |= input_assembly;
    flush_deferred_queries_in_rendering();
    uint64_t words[2] = {};
    if (split_draw) { // the copy-mesh's words: this draw's InstanceRecord and its group's records (push 64, 72)
        if (zerocut)
            zc_add_draw(*info_.split, ind_bda, words);
        else
            split_add_draw(*info_.split, ind_bda, words);
        const uint32_t word_off = (natpix && !natpix_v1lean()) ? 152u : 64u;
        push_data(word_off, words, 8); // gate 67 (5B): the native copy-mesh reads 152
        if (__builtin_expect(info_.split->native_copy != VK_NULL_HANDLE, 0)) { // gate 69: the first draws' push state
            static std::atomic<uint32_t> dumped[2];
            if (dumped[natpix].fetch_add(1, std::memory_order_relaxed) < 4) {
                const auto* b = static_cast<const uint8_t*>(binder_->push_block_data(false));
                std::string hex;
                char t[4];
                for (uint32_t i = 0; i < 152; ++i) {
                    std::snprintf(t, sizeof t, "%02x", b[i]);
                    hex += t;
                    if ((i & 7) == 7)
                        hex += ' ';
                }
                std::fprintf(stderr, "[gfx] natpix dump %s frame %llu pso %p native_views %d heap_words %u record %016llx "
                                     "push[0..151] %s\n",
                             natpix ? "NATIVE" : "v1", static_cast<unsigned long long>(rec_->closed_frame), st_.pso,
                             int(binder_->native_views(false)), native_heap_words_idx_,
                             static_cast<unsigned long long>(words[0]), hex.c_str());
            }
        }
    }
    const bool can_coalesce = !split_draw && !capturing_ && !profiling_ && !sentinel_on_ &&
                              !ctx_.cmd_set_checkpoint_nv() && active_queries_ == 0 && !crumbs_;
    if (__builtin_expect(prof_qp != VK_NULL_HANDLE, 0)) {
        flush_indirect_draw_run_if_active();
        const uint32_t idx = prof_q % Recording::kProfileTsPerPool;
        record_cmd(vkCmdWriteTimestamp2, kProfileStamp, prof_qp, idx);
        record_cmd(mesh_indirect_fn_, ind_buf, ind_off, c->max_count, ind_stride);
        record_cmd(vkCmdWriteTimestamp2, kProfileStamp, prof_qp, idx + 1);
        const PipelineProfileInfo pi = pipeline_profile_info(st_.pso);
        rec_->profile_ops.push_back({4,
                                     uint8_t(active_rtv_count_),
                                     uint8_t(active_dsv_ != nullptr),
                                     1,
                                     c->max_count,
                                     stride,
                                     0,
                                     0,
                                     0,
                                     0,
                                     active_ext_.width,
                                     active_ext_.height,
                                     pi.pso_hash,
                                     {pi.stage_hash[0], pi.stage_hash[1], pi.stage_hash[2]},
                                     prof_q,
                                     prof_q + 1,
                                     UINT32_MAX,
                                     cur_pass_id_});
    } else if (can_coalesce) {
        auto& p = pending_ind_draw_;
        bool merged = false;
        if (p.kind == PendingIndirectDraw::Kind::None) {
            p = {PendingIndirectDraw::Kind::Mesh, ind_buf, ind_off, c->max_count, ind_stride, 12u, c->max_count > 1u};
            merged = true;
        } else if (p.kind == PendingIndirectDraw::Kind::Mesh && p.buffer == ind_buf &&
                   uint64_t(p.count) + uint64_t(c->max_count) <= ctx_.max_draw_indirect_count()) {
            if (!p.stride_locked) {
                if (ind_off > p.offset) {
                    const uint64_t delta = ind_off - p.offset;
                    if (delta >= 12u && (delta & 3u) == 0u && delta <= UINT32_MAX &&
                        (c->max_count == 1u || delta == ind_stride)) {
                        p.stride = uint32_t(delta);
                        p.stride_locked = true;
                        p.count += c->max_count;
                        ++stats_.indirect_draws_coalesced;
                        merged = true;
                    }
                }
            } else if ((c->max_count == 1u || ind_stride == p.stride) &&
                       ind_off == p.offset + uint64_t(p.count) * uint64_t(p.stride)) {
                p.count += c->max_count;
                ++stats_.indirect_draws_coalesced;
                merged = true;
            }
        }
        if (!merged) {
            flush_pending_indirect_draw();
            p = {PendingIndirectDraw::Kind::Mesh, ind_buf, ind_off, c->max_count, ind_stride, 12u, c->max_count > 1u};
        }
    } else {
        flush_indirect_draw_run_if_active();
        record_cmd(mesh_indirect_fn_, ind_buf, ind_off, c->max_count, ind_stride);
    }
    if (natpix && natpix_rest()) { // gate 67 (5B): the complement: groups without a record (overflow) through the translated mode-5 pair
        bind_guest_pipeline(false, info_.split->native_rest);
        bind_flags_ |= kBindNoInitial;
        bind_arguments(false); // the twin's v1 form again (the native draw's views switched back)
        push_data(64u, words, 8);
        record_cmd(mesh_indirect_fn_, ind_buf, ind_off, c->max_count, ind_stride);
    }
    Image* const depth_written_img =
        (dsv_depth_writable(active_dsv_, active_dsv_flags_) && (!info_.dyn || info_.dyn->depth_write_enable))
            ? active_dsv_->image
            : nullptr;
    if (__builtin_expect(census_cur_ >= 0, 0)) // gate 69: the census depth write
        census_depth(depth_written_img);
    if (active_dsv_ && dsv_any_writable(active_dsv_, active_dsv_flags_)) // gate 79: attachment tracking
        Recording::p3_note(rec_->p3_ds_written, reinterpret_cast<uint64_t>(active_dsv_->image->image));
    for (uint32_t i = 0; i < active_rtv_count_ && i < 8; ++i)
        if (active_rtvs_[i])
            Recording::p3_note(rec_->p3_rt_images, reinterpret_cast<uint64_t>(active_rtvs_[i]->image->image));
    const bool dsv_writes = dsv_any_writable(active_dsv_, active_dsv_flags_);
    const bool has_rtv = active_rtv_count_ != 0;
    const bool has_dsv = active_dsv_ != nullptr;
    if (__builtin_expect(capturing_, 0)) {
        note_capture_draw(SurveyOpKind::MeshIndirect, c->max_count, stride, 0u);
        if (watch_this_draw_)
            end_rendering();
    }
    ++stats_.draws;
    if (split_draw) { // push bytes 64..79 were overwritten: re-push whole blocks next time
        known_push_bytes_ = 0;
        binder_->invalidate_pushed();
    }
    note_indirect_read(c->arg_address, args, span);
    if (depth_written_img)
        invalidate_twin_depth_seed(depth_written_img);
    unbarriered_prods_ |= kProdGfxShader | (has_rtv ? kProdColorAtt : 0) | (dsv_writes ? kProdDepthAtt : 0);
    if (__builtin_expect(RuntimeInvariants::enabled(), 0)) {
        inv_note_consumer_cold(false, true, has_dsv, true);
        inv_seg_meta_.wrote_storage = true;
        if (dsv_writes)
            inv_seg_meta_.wrote_depth = true;
    }
    if (__builtin_expect(packet != UINT32_MAX, 0))
        end_graphics_packet(packet);
    note_work(false);
}

Translator::IndirectArgsPrep Translator::prep_indirect_args(IndirectSentinel::Kind kind, const CmdExecuteIndirect* c,
                                                            uint32_t stride, const memory::GpuSpan& args,
                                                            const memory::GpuSpan* count, uint32_t scale_x) {
    // indirect_args_prep.comp's push data.
    struct Push {
        uint64_t src_va, dst_va, count_va, ring_va;
        uint32_t stride_bytes, count, scale_x, words;
        uint32_t cap[3], work_words;
        uint64_t work_cap;
        uint32_t op_id, ring_mask;
    };
    static_assert(sizeof(Push) == 80u);
    const bool draw = kind == IndirectSentinel::Kind::Draw || kind == IndirectSentinel::Kind::DrawIndexed;
    const uint32_t words = kind == IndirectSentinel::Kind::Draw          ? 4u
                           : kind == IndirectSentinel::Kind::DrawIndexed ? 5u
                                                                         : 3u;
    const uint64_t records_bytes = uint64_t(c->max_count) * words * 4u;
    IndirectArgsPrep out{};
    uint64_t dst_bda = 0;
    out.buffer = ctx_.recording_indirect_scratch(*rec_, records_bytes + (count ? 4u : 0u), out.offset, dst_bda);
    out.device_address = dst_bda;
    out.stride = words * 4u;
    out.count_offset = out.offset + records_bytes;

    Push push{args.device_address,
              dst_bda,
              count ? uint64_t(count->device_address) : 0u,
              0u,
              stride,
              c->max_count,
              scale_x,
              words,
              {UINT32_MAX, UINT32_MAX, UINT32_MAX},
              0u,
              UINT64_MAX,
              0u,
              0u};
    if (sentinel_on_) {
        IndirectSentinel& sentinel = ctx_.indirect_sentinel();
        const IndirectSentinel::Caps& caps = sentinel.caps();
        const PipelineProfileInfo pi = pipeline_profile_info(st_.pso);
        IndirectSentinel::Op op{};
        op.rec_id = rec_->diag_rec_id;
        op.op_idx = diag_op_idx_ - 1;
        op.kind = kind;
        op.pso_hash = pi.pso_hash;
        op.stage_hash = pi.stage_hash[0];
        op.arg_guest = c->arg_address;
        op.arg_device = args.device_address;
        op.count_guest = c->count_address;
        op.count_device = count ? uint64_t(count->device_address) : 0u;
        op.stride = stride;
        op.max_count = c->max_count;
        push.op_id = sentinel.note_op(op);
        push.ring_va = sentinel.ring_address();
        push.ring_mask = sentinel.ring_mask();
        if (draw) {
            push.work_words = 2; // vertex (index) count x instances
            push.work_cap = caps.draw_work;
        } else {
            const uint32_t* axis = kind == IndirectSentinel::Kind::Mesh ? caps.mesh : caps.dispatch;
            std::copy_n(axis, 3, push.cap);
            push.work_words = 3;
            push.work_cap = kind == IndirectSentinel::Kind::Mesh ? caps.mesh_work : caps.dispatch_work;
        }
    }

    if (kind == IndirectSentinel::Kind::Dispatch && ctx_.config().diag.indirect_guard) {
        // The device's limits (indirect_guard_caps.h); the folded path checks its own 16-bit axes. Preserve the
        // sentinel's additional product limit and writer attribution if both switches are requested.
        const uint32_t device[3] = {ctx_.max_compute_work_group_count(0), ctx_.max_compute_work_group_count(1),
                                    ctx_.max_compute_work_group_count(2)};
        clamp_indirect_guard_dispatch_caps(push.cap, device);
        push.work_words = 3;
    }

    // Guest barriers before ExecuteIndirect only target DRAW_INDIRECT / INDIRECT_COMMAND_READ; make any prior
    // producer writes visible to the prep pass's reads.
    VkMemoryBarrier2 pre_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    pre_mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    pre_mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    pre_mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    pre_mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
    VkDependencyInfo pre_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    pre_dep.memoryBarrierCount = 1u;
    pre_dep.pMemoryBarriers = &pre_mb;
    record_cmd(vkCmdPipelineBarrier2, &pre_dep);

    record_cmd(vkCmdBindPipeline, VK_PIPELINE_BIND_POINT_COMPUTE, ctx_.indirect_args_prep_pipeline());
    bound_compute_ = VK_NULL_HANDLE;
    known_push_bytes_ = 0;
    bind_flags_ |= kBindNoInitial;
    last_pushed_zero_span_addr_ = 0;
    last_pushed_heap_words_valid_ = false;
    last_pushed_quad_sample_mask_ = 0;
    last_pushed_quad_sample_mask_valid_ = false;
    VkPushDataInfoEXT pdi{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
    pdi.offset = 0u;
    pdi.data = {&push, sizeof(push)};
    record_cmd(ctx_.cmd_push_data(), &pdi);
    shadow_push(0u, &push, uint32_t(sizeof push));
    record_cmd(vkCmdDispatch, (c->max_count + 63u) / 64u, 1u, 1u);

    // The consumer's argument fetch, and with the sentinel the host's read of the ring once the batch retires.
    VkMemoryBarrier2 post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    post_mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    post_mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    post_mb.dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | (sentinel_on_ ? VK_PIPELINE_STAGE_2_HOST_BIT : 0) |
                           (__builtin_expect(capturing_, 0) ? VK_PIPELINE_STAGE_2_COPY_BIT : 0ull);
    post_mb.dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | (sentinel_on_ ? VK_ACCESS_2_HOST_READ_BIT : 0) |
                            (__builtin_expect(capturing_, 0) ? VK_ACCESS_2_TRANSFER_READ_BIT : 0ull);
    VkDependencyInfo post_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    post_dep.memoryBarrierCount = 1u;
    post_dep.pMemoryBarriers = &post_mb;
    record_cmd(vkCmdPipelineBarrier2, &post_dep);
    return out;
}

void Translator::dispatch_indirect(const CmdExecuteIndirect* c, uint32_t stride, const PreResolvedIndirectSpans* pre) {
    CmdDraw at{};
    at.slot = 61;
    end_rendering();
    flush_pending_clears();
    if (c->count_address)
        stop_close("ExecuteIndirect (list slot 61) of compute dispatches with a count buffer is not built");
    if (stride < 12)
        stop_close("a signature of compute dispatches with a %llu-byte stride (three group counts take 12)", stride);
    refresh_compute_info();
    const VkPipeline pipe = compute_info_.pipeline;
    if (!pipe)
        needs_program(&at, "ExecuteIndirect of compute dispatches");
    require_thread_counts_read(false, compute_info_.reads_thread_counts, 61);
    prepare_compute_binder();
    if (const uint64_t keys = uint64_t(compute_info_.root_key) << 32 | binder_->bound_key(true);
        __builtin_expect(keys != compute_key_checked_, 0)) {
        require_root_key(compute_info_.root_key, binder_->bound_key(true), 61);
        compute_key_checked_ = keys;
    }
    if (!c->max_count)
        return;
    const uint64_t span = uint64_t(stride) * (c->max_count - 1) + 12;
    const uint64_t prog_hash = pipeline_program_hash(st_.pso);
    if (__builtin_expect(is_native_depth_copy_hash(prog_hash), 0))
        count_depth_copy_native_not_attempted();
    else if (__builtin_expect(prog_hash == kPostfxDepthUpscaleHash, 0))
        count_depth_upscale_native_not_attempted();
    TwinUse twins[kMaxTwinViews];
    const bool skip_twin_scan = compute_info_.uav_slots.known && compute_info_.uav_slots.runs == 0 &&
                                !compute_info_.uav_slots.overflow && !compute_info_.uav_has_unbounded &&
                                !compute_info_.direct_uav_image_possible && st_.pso == trace_pso_ && binder_ &&
                                trace_pso_rl_[1] == cmp_uav_prog_layout_ &&
                                binder_->layout(true) == cmp_uav_bound_layout_ && !cmp_uav_layout_unbounded_;
    // Scans UAV slots for unknown_write / admission tracking and stops loudly if an indirect dispatch binds a depth
    // UAV.
    if (__builtin_expect(!skip_twin_scan, 1))
        (void)twin_views_of_dispatch(twins);
    if (__builtin_expect((seg_entry_owed_ & (kDomCompute | kDomIndirect)) != 0, 0))
        settle_owed_dependency(ConsumerInfo{.domains = kDomCompute | kDomIndirect});
    const memory::GpuSpan args =
        resolve_indirect_checked(ind_span_, c->arg_address, span, false, "ExecuteIndirect(Dispatch)",
                                 pre ? pre->match_arg(c->arg_address, span) : nullptr);
    if (!heaps_bound_)
        bind_descriptor_heaps();
    VkBuffer ind_buf = args.buffer;
    uint64_t ind_off = args.offset;
    uint32_t ind_stride = stride;
    // Translator per-wave workgroup splitting (Description::wave_groups > 1) requires host WorkGroupID.x to cover
    // `console_gx * wave_groups` groups. Direct Dispatch scales groups[0] on the CPU; ExecuteIndirect scales the
    // GPU-written gx into a dense copy, which the indirect-argument sentinel also checks. Run before
    // select_effective_pipeline() so the indirect argument preparation can restore the root push data.
    if (__builtin_expect(compute_info_.wave_groups > 1u || sentinel_on_ || ctx_.config().diag.indirect_guard, 0)) {
        const IndirectArgsPrep p = prep_indirect_args(IndirectSentinel::Kind::Dispatch, c, stride, args, nullptr,
                                                      std::max(1u, compute_info_.wave_groups));
        ind_buf = p.buffer;
        ind_off = p.offset;
        ind_stride = p.stride;
    }
    const bool allow_pgo = pending_twin_count_ == 0 && compute_info_.wave_groups <= 1u;
    const VkPipeline eff_pipe = select_effective_pipeline(true, pipe, allow_pgo);
    record_pool_desc_scan(true, "ExecuteIndirect(Dispatch)");
    if (__builtin_expect(ctx_.config().diag.compute_reemit, 0))
        reemit_compute_state();
    if (!heaps_bound_)
        bind_descriptor_heaps();
    bind_guest_pipeline(true, eff_pipe);
    if (__builtin_expect(census::enabled(), 0))
        census_dispatch(); // perf-frametime gate 67
    bind_arguments(true);
    std::vector<std::pair<uint32_t, ImageView*>> cap_uavs, cap_srvs;
    uint32_t cap_pre_idx = UINT32_MAX;
    PipelineProfileInfo cap_pi{};
    const uint32_t cap_dim[3] = {c->max_count, stride, 0};
    if (__builtin_expect(capturing_, 0)) {
        cap_pi = pipeline_profile_info(st_.pso);
        if (ctx_.frame_capture().needs_compute_views(cap_pi))
            collect_compute_views(cap_uavs, cap_srvs);
        const FrameCaptureIndirectArgs dispatch_args{args.buffer,         args.offset,  c->arg_address,
                                                     args.device_address, c->max_count, stride};
        const FrameCaptureExecMeta em = make_capture_exec_meta(cap_pi, last_pipe_mode_);
        cap_pre_idx = ctx_.frame_capture().record_compute_pre(
            *rec_, cmd_, capture_frame_, true, cap_pi, cap_dim, compute_info_.console_group, cap_uavs, cap_srvs,
            binder_, &compute_info_.uav_slots, diag_op_idx_ - 1, &dispatch_args,
            pipeline_own_root_layout(st_.pso, true), pipeline_used_table_slots(st_.pso), &em);
        if (cap_pre_idx != UINT32_MAX && ctx_.frame_capture().captures_refs_at(diag_op_idx_ - 1)) {
            if (__builtin_expect(ctx_.config().diag.compute_reemit, 0))
                reemit_compute_state();
            if (!heaps_bound_)
                bind_descriptor_heaps();
            bound_compute_ = VK_NULL_HANDLE;
            bind_flags_ |= kBindNoInitial;
            bind_guest_pipeline(true, eff_pipe);
            bind_arguments(true);
        }
        uint64_t trace_addr = 0;
        if (const VkPipeline trace_pipeline = bind_packet_trace(cap_pre_idx, &trace_addr)) {
            last_pipe_mode_ = CapturePipeMode::Trace;
            if (__builtin_expect(ctx_.config().diag.compute_reemit, 0))
                reemit_compute_state();
            if (!heaps_bound_)
                bind_descriptor_heaps();
            bind_guest_pipeline(true, trace_pipeline);
            bind_arguments(true);
            push_packet_trace(trace_addr);
        }
    }
    // Argument readback adds a transfer and a copy-to-compute dependency before each profiled indirect call.
    uint32_t args_row = UINT32_MAX;
    if (__builtin_expect(profiling_ && ctx_.frame_profile_indirect_args(), 0))
        args_row = acquire_profile_args_row(args);
    const uint32_t span_q = profile_span_begin(true);
    if (__builtin_expect(shader_run_selected_, 0))
        note_shader_run_dispatch(c->max_count);
    for (uint32_t i = 0; i < c->max_count; ++i) {
        note_push_history();
        record_cmd(vkCmdDispatchIndirect, ind_buf, ind_off + uint64_t(i) * ind_stride);
        ++stats_.dispatches;
    }
    record_indirect_dispatch_bookkeeping(c->arg_address, args, span, c->max_count, /*record_uav_table_reads=*/false);
    profile_span_end(span_q, Recording::kProfileDispatchIndirect, c->max_count, true);
    if (__builtin_expect(args_row != UINT32_MAX, 0))
        rec_->profile_ops.back().args_row = args_row;
    if (__builtin_expect(capturing_, 0)) {
        const FrameCaptureExecMeta em = make_capture_exec_meta(cap_pi, last_pipe_mode_);
        ctx_.frame_capture().record_compute_post(*rec_, cmd_, cap_pre_idx, capture_frame_, true, cap_pi, cap_dim,
                                                 compute_info_.console_group, cap_uavs, cap_srvs, &em);
    }
}

void Translator::draw_indirect(const CmdExecuteIndirect* c, uint32_t stride, bool indexed,
                               const PreResolvedIndirectSpans* pre) {
    CmdDraw at{};
    at.slot = 61;
    const uint32_t elem_bytes = indexed ? 20u : 16u;
    if (stride < elem_bytes)
        stop_close(indexed ? "a signature of indexed indirect draws with a %llu-byte stride (needs at least %llu)"
                           : "a signature of indirect draws with a %llu-byte stride (needs at least %llu)",
                   stride, elem_bytes);
    refresh_graphics_draw_info(); // before binding: a native-v1 pipeline's root views take another form
    if (__builtin_expect(st_.topology != topology_checked_, 0)) {
        topology_ = check_topology(&at);
        topology_checked_ = st_.topology;
    }
    const DrawTopology& t = topology_;
    if (__builtin_expect(!info_.pipeline || !info_.topology_type, 0))
        needs_program(&at, indexed ? "ExecuteIndirect of DrawIndexed" : "ExecuteIndirect of Draw");
    prepare_graphics_binder();
    if (const uint64_t keys = uint64_t(info_.root_key) << 32 | binder_->bound_key(false);
        __builtin_expect(keys != key_checked_, 0)) {
        require_root_key(info_.root_key, binder_->bound_key(false), 61);
        key_checked_ = keys;
    }
    if (!c->max_count)
        return;
    record_graphics_uav_writes();
    const uint64_t span = uint64_t(stride) * (c->max_count - 1) + elem_bytes;
    const char* ind_kind = indexed ? "ExecuteIndirect(DrawIndexed)" : "ExecuteIndirect(Draw)";
    const memory::GpuSpan args = resolve_indirect_checked(ind_span_, c->arg_address, span, false, ind_kind,
                                                          pre ? pre->match_arg(c->arg_address, span) : nullptr);
    memory::GpuSpan count_span{};
    if (c->count_address)
        count_span = resolve_indirect_checked(cnt_span_, c->count_address, 4, true, ind_kind,
                                              pre ? pre->match_cnt(c->count_address, 4) : nullptr);
    // The indirect-argument sentinel checks the records (and the count word) into a dense copy the draw reads
    // instead (a compute pass: outside dynamic rendering, which begin_rendering below resumes; it replaces the push
    // data).
    VkBuffer ind_buf = args.buffer, cnt_buf = count_span.buffer;
    uint64_t ind_off = args.offset, cnt_off = count_span.offset;
    uint32_t ind_stride = stride;
    if (__builtin_expect(sentinel_on_, 0)) {
        end_rendering();
        if (!heaps_bound_)
            bind_descriptor_heaps();
        const IndirectArgsPrep p =
            prep_indirect_args(indexed ? IndirectSentinel::Kind::DrawIndexed : IndirectSentinel::Kind::Draw, c, stride,
                               args, c->count_address ? &count_span : nullptr, 1u);
        ind_buf = p.buffer;
        ind_off = p.offset;
        ind_stride = p.stride;
        if (c->count_address) {
            cnt_buf = p.buffer;
            cnt_off = p.count_offset;
        }
    }
    prepare_graphics_draw_pipeline();
    bind_arguments(false);
    record_pool_desc_scan(false, indexed ? "ExecuteIndirect(DrawIndexed)" : "ExecuteIndirect(Draw)");
    const uint32_t span_q = profile_span_alloc();
    const FrameCaptureIndirectArgs packet_args{args.buffer,         args.offset,  c->arg_address,
                                               args.device_address, c->max_count, stride};
    const FrameCaptureIndirectArgs packet_count{
        count_span.buffer, count_span.offset, c->count_address, count_span.device_address, 1, 4};
    const uint32_t packet = capturing_
                                ? begin_graphics_packet(t,
                                                        indexed ? GraphicsPacketCapture::Launch::IndexedIndirect
                                                                : GraphicsPacketCapture::Launch::DrawIndirect,
                                                        {}, &packet_args, c->count_address ? &packet_count : nullptr)
                                : UINT32_MAX;
    if (!rendering_ || st_.targets_changed) {
        begin_rendering(&at);
        if (__builtin_expect(bound_graphics_ == VK_NULL_HANDLE, 0)) {
            prepare_graphics_draw_pipeline();
            bind_arguments(false);
        }
    }
    if (const uint32_t todo = (alias_targets_ & info_.alias_rw_mask) & ~alias_seen_; __builtin_expect(todo != 0, 0))
        alias_draw(todo);
    if (st_.dirty || (info_.vertex_bindings & ~valid_vbs_))
        apply_draw_state(&at, t, indexed);
    flush_deferred_queries_in_rendering();
    const bool can_coalesce = !capturing_ && !profiling_ && !sentinel_on_ && !ctx_.cmd_set_checkpoint_nv() &&
                              active_queries_ == 0 && !c->count_address && !crumbs_ &&
                              (c->max_count == 1u || (ind_stride & 3u) == 0u);
    if (can_coalesce) {
        const PendingIndirectDraw::Kind kind =
            indexed ? PendingIndirectDraw::Kind::DrawIndexed : PendingIndirectDraw::Kind::Draw;
        auto& p = pending_ind_draw_;
        bool merged = false;
        if (p.kind == PendingIndirectDraw::Kind::None) {
            p = {kind, ind_buf, ind_off, c->max_count, ind_stride, elem_bytes, c->max_count > 1u};
            merged = true;
        } else if (p.kind == kind && p.buffer == ind_buf &&
                   uint64_t(p.count) + uint64_t(c->max_count) <= ctx_.max_draw_indirect_count()) {
            if (!p.stride_locked) {
                if (ind_off > p.offset) {
                    const uint64_t delta = ind_off - p.offset;
                    if (delta >= elem_bytes && (delta & 3u) == 0u && delta <= UINT32_MAX &&
                        (c->max_count == 1u || delta == ind_stride)) {
                        p.stride = uint32_t(delta);
                        p.stride_locked = true;
                        p.count += c->max_count;
                        ++stats_.indirect_draws_coalesced;
                        merged = true;
                    }
                }
            } else if ((c->max_count == 1u || ind_stride == p.stride) &&
                       ind_off == p.offset + uint64_t(p.count) * uint64_t(p.stride)) {
                p.count += c->max_count;
                ++stats_.indirect_draws_coalesced;
                merged = true;
            }
        }
        if (!merged) {
            flush_pending_indirect_draw();
            p = {kind, ind_buf, ind_off, c->max_count, ind_stride, elem_bytes, c->max_count > 1u};
        }
    } else {
        flush_indirect_draw_run_if_active();
        profile_stamp(span_q);
        if (indexed) {
            if (c->count_address)
                record_cmd(vkCmdDrawIndexedIndirectCount, ind_buf, ind_off, cnt_buf, cnt_off, c->max_count, ind_stride);
            else
                record_cmd(vkCmdDrawIndexedIndirect, ind_buf, ind_off, c->max_count, ind_stride);
        } else {
            if (c->count_address)
                record_cmd(vkCmdDrawIndirectCount, ind_buf, ind_off, cnt_buf, cnt_off, c->max_count, ind_stride);
            else
                record_cmd(vkCmdDrawIndirect, ind_buf, ind_off, c->max_count, ind_stride);
        }
        profile_span_end(span_q, Recording::kProfileDrawIndirect, c->max_count, true);
    }
    Image* const depth_written_img =
        (dsv_depth_writable(active_dsv_, active_dsv_flags_) && (!info_.dyn || info_.dyn->depth_write_enable))
            ? active_dsv_->image
            : nullptr;
    if (__builtin_expect(census_cur_ >= 0, 0)) // gate 69: the census depth write
        census_depth(depth_written_img);
    if (active_dsv_ && dsv_any_writable(active_dsv_, active_dsv_flags_)) // gate 79: attachment tracking
        Recording::p3_note(rec_->p3_ds_written, reinterpret_cast<uint64_t>(active_dsv_->image->image));
    for (uint32_t i = 0; i < active_rtv_count_ && i < 8; ++i)
        if (active_rtvs_[i])
            Recording::p3_note(rec_->p3_rt_images, reinterpret_cast<uint64_t>(active_rtvs_[i]->image->image));
    const bool dsv_writes = dsv_any_writable(active_dsv_, active_dsv_flags_);
    const bool has_rtv = active_rtv_count_ != 0;
    const bool has_dsv = active_dsv_ != nullptr;
    if (__builtin_expect(capturing_, 0)) {
        note_capture_draw(SurveyOpKind::DrawIndirect, c->max_count, stride, indexed ? 1u : 0u);
        if (watch_this_draw_)
            end_rendering();
    }
    ++stats_.draws;
    note_indirect_read(c->arg_address, args, span, c->count_address, c->count_address ? &count_span : nullptr);
    if (depth_written_img)
        invalidate_twin_depth_seed(depth_written_img);
    unbarriered_prods_ |= kProdGfxShader | (has_rtv ? kProdColorAtt : 0) | (dsv_writes ? kProdDepthAtt : 0);
    if (__builtin_expect(RuntimeInvariants::enabled(), 0)) {
        inv_note_consumer_cold(false, true, has_dsv, true);
        inv_seg_meta_.wrote_storage = true;
        if (dsv_writes)
            inv_seg_meta_.wrote_depth = true;
    }
    if (__builtin_expect(packet != UINT32_MAX, 0))
        end_graphics_packet(packet);
    note_work(false);
}

void Translator::draw_mesh_direct(const CmdDraw* c) {
    if (!mesh_direct_fn_)
        mesh_direct_fn_ =
            reinterpret_cast<PFN_vkCmdDrawMeshTasksEXT>(vkGetDeviceProcAddr(ctx_.device(), "vkCmdDrawMeshTasksEXT"));
    if (!mesh_direct_fn_)
        stop_close("DispatchMesh (list slot 129), and this device lacks VK_EXT_mesh_shader");
    // Vulkan forbids a mesh draw inside a pipeline-statistics query (its vertex and primitive counters).
    if (statistics_queries_)
        stop_close("DispatchMesh (list slot 129) inside a pipeline-statistics query, which Vulkan cannot count");
    refresh_graphics_draw_info(); // before binding: a native-v1 pipeline's root views take another form
    if (!info_.pipeline)
        needs_program(c, "DispatchMesh");
    if (!info_.mesh)
        stop_loudly(("DispatchMesh (list slot 129) under pipeline " + describe_pipeline(st_.pso) +
                     ", which has no mesh program")
                        .c_str(),
                    0);
    // Scarlett 1D DispatchMesh convention: normalize {gx > 0, 0, 0} -> {gx, 1, 1}, while preserving genuine 3D
    // zero-work launches ({gx, 0, gz!=0} or {gx, gy!=0, 0}) and {0, 0, 0} as zero-work no-ops.
    uint32_t gx = c->a;
    uint32_t gy = c->b;
    uint32_t gz = c->c;
    if (gx != 0u && gy == 0u && gz == 0u) {
        gy = 1u;
        gz = 1u;
    }
    if (!gx || !gy || !gz)
        return;
    if (try_hold_mesh_draw(c, /*is_indirect=*/false, gx, gy, gz, VK_NULL_HANDLE, 0u, 0u)) {
        Image* const depth_written_img =
            (dsv_depth_writable(active_dsv_, active_dsv_flags_) && (!info_.dyn || info_.dyn->depth_write_enable))
                ? active_dsv_->image
                : nullptr;
    if (__builtin_expect(census_cur_ >= 0, 0)) // gate 69: the census depth write
        census_depth(depth_written_img);
    if (active_dsv_ && dsv_any_writable(active_dsv_, active_dsv_flags_)) // gate 79: attachment tracking
        Recording::p3_note(rec_->p3_ds_written, reinterpret_cast<uint64_t>(active_dsv_->image->image));
    for (uint32_t i = 0; i < active_rtv_count_ && i < 8; ++i)
        if (active_rtvs_[i])
            Recording::p3_note(rec_->p3_rt_images, reinterpret_cast<uint64_t>(active_rtvs_[i]->image->image));
        const bool dsv_writes = dsv_any_writable(active_dsv_, active_dsv_flags_);
        const bool has_rtv = active_rtv_count_ != 0;
        const bool has_dsv = active_dsv_ != nullptr;
        ++stats_.draws;
        if (depth_written_img)
            invalidate_twin_depth_seed(depth_written_img);
        unbarriered_prods_ |= kProdGfxShader | (has_rtv ? kProdColorAtt : 0) | (dsv_writes ? kProdDepthAtt : 0);
        if (__builtin_expect(RuntimeInvariants::enabled(), 0)) {
            inv_note_consumer_cold(false, true, has_dsv, false);
            inv_seg_meta_.wrote_storage = true;
            if (dsv_writes)
                inv_seg_meta_.wrote_depth = true;
        }
        note_work(false);
        return;
    }
    flush_ms_run_if_active();
    prepare_graphics_binder();
    if (const uint64_t keys = uint64_t(info_.root_key) << 32 | binder_->bound_key(false); keys != key_checked_) {
        require_root_key(info_.root_key, binder_->bound_key(false), 129);
        key_checked_ = keys;
    }
    record_graphics_uav_writes();
    prepare_graphics_draw_pipeline();
    bind_arguments(false);
    record_pool_desc_scan(false, "DispatchMesh");
    const uint32_t packet =
        capturing_ ? begin_graphics_packet(topology_, GraphicsPacketCapture::Launch::Mesh, {gx, gy, gz}) : UINT32_MAX;
    if (!rendering_ || st_.targets_changed) {
        begin_rendering(c);
        if (__builtin_expect(bound_graphics_ == VK_NULL_HANDLE, 0)) {
            prepare_graphics_draw_pipeline();
            bind_arguments(false);
        }
    }
    if (const uint32_t todo = (alias_targets_ & info_.alias_rw_mask) & ~alias_seen_; __builtin_expect(todo != 0, 0))
        alias_draw(todo);
    // The fixed-function state a vertex draw sets too; the input assembler's (topology, vertex and index buffers)
    // stays pending for the next vertex draw.
    constexpr uint32_t kInputAssembly = kDirtyTopology | kDirtyVertexBuffers | kDirtyIndexBuffer;
    const uint32_t input_assembly = st_.dirty & kInputAssembly;
    st_.dirty &= ~kInputAssembly;
    if (st_.dirty || (info_.vertex_bindings & ~valid_vbs_))
        apply_draw_state(c, topology_, false);
    st_.dirty |= input_assembly;
    flush_indirect_draw_run_if_active();
    flush_deferred_queries_in_rendering();
    record_cmd(mesh_direct_fn_, gx, gy, gz);
    Image* const depth_written_img =
        (dsv_depth_writable(active_dsv_, active_dsv_flags_) && (!info_.dyn || info_.dyn->depth_write_enable))
            ? active_dsv_->image
            : nullptr;
    if (__builtin_expect(census_cur_ >= 0, 0)) // gate 69: the census depth write
        census_depth(depth_written_img);
    if (active_dsv_ && dsv_any_writable(active_dsv_, active_dsv_flags_)) // gate 79: attachment tracking
        Recording::p3_note(rec_->p3_ds_written, reinterpret_cast<uint64_t>(active_dsv_->image->image));
    for (uint32_t i = 0; i < active_rtv_count_ && i < 8; ++i)
        if (active_rtvs_[i])
            Recording::p3_note(rec_->p3_rt_images, reinterpret_cast<uint64_t>(active_rtvs_[i]->image->image));
    const bool dsv_writes = dsv_any_writable(active_dsv_, active_dsv_flags_);
    const bool has_rtv = active_rtv_count_ != 0;
    const bool has_dsv = active_dsv_ != nullptr;
    if (__builtin_expect(capturing_, 0)) {
        note_capture_draw(SurveyOpKind::MeshDirect, gx, gy, gz);
        if (watch_this_draw_)
            end_rendering();
    }
    ++stats_.draws;
    if (depth_written_img)
        invalidate_twin_depth_seed(depth_written_img);
    unbarriered_prods_ |= kProdGfxShader | (has_rtv ? kProdColorAtt : 0) | (dsv_writes ? kProdDepthAtt : 0);
    if (__builtin_expect(RuntimeInvariants::enabled(), 0)) {
        inv_note_consumer_cold(false, true, has_dsv, false);
        inv_seg_meta_.wrote_storage = true;
        if (dsv_writes)
            inv_seg_meta_.wrote_depth = true;
    }
    if (__builtin_expect(packet != UINT32_MAX, 0))
        end_graphics_packet(packet);
    note_work(false);
}

} // namespace host::gfx::xlat_detail
