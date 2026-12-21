#include "gfx/vk_translate_internal.h"

#include <cstdlib>

// Image barrier ingestion, RT-pool / placed-image alias hand-off transitions, subresource discard tracking, and
// attachment/copy/clear hazard ordering.

namespace host::gfx::xlat_detail {

namespace {

// GFX_DISCARD_ZERO_FILL=0 turns the discard zero-fill (barrier_rules.h discard_needs_zero_fill) off, for testing
// whether it clobbers a neighbouring image on a card (a fixed black block at the top left on a Radeon at 2560x1440).
// Read once; unset or anything else keeps it on.
bool discard_zero_fill_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("GFX_DISCARD_ZERO_FILL");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

} // namespace

void Translator::note_image_barrier_record(const CmdImageBarrier* c) {
    const bool is_enhanced = (c->aux & 1u) != 0u;
    const bool is_discard = (c->aux & 2u) != 0u;
    if (is_enhanced)
        ++census_.enhanced_texture;
    else
        ++census_.legacy_transition_image;
    const bool aliased = c->image && c->image->has_aliased_backing();
    const bool is_undef_layout = is_enhanced && c->layout_before == 0xFFFFFFFFu;
    const bool retiring_to_undef = is_enhanced && c->layout_after == 0xFFFFFFFFu;
    const bool intralist_pool_handoff = !retiring_to_undef && note_intralist_pool_handoff(c->image);
    const bool is_alias_handoff =
        !retiring_to_undef && (is_discard || (aliased && is_undef_layout) || intralist_pool_handoff);

    // Case B: Discard (D3D12_TEXTURE_BARRIER_FLAG_DISCARD) or LAYOUT_UNDEFINED on a physically aliased image hands off
    // shared RT/pool memory from an arbitrary prior image writer/reader to this image. Queue an explicit Vulkan
    // UNDEFINED -> GENERAL image memory barrier (emitted inside emit_dep(), never dropped on !work_since_barrier_) and
    // record the exact decoded subresource range as discarded so begin_rendering() uses VK_ATTACHMENT_LOAD_OP_DONT_CARE
    // only for covered attachments/aspects while preserving untouched mips, layers, and depth/stencil planes.
    if (is_alias_handoff) {
        if (c->image) {
            Image* img = c->image;
            const uint32_t mips = std::max(1u, img->mips);
            const uint32_t layers = std::max(1u, img->layers);
            const uint8_t img_aspects = uint8_t(img->aspects);
            RuntimeInvariants::AliasRegionSpec spec{};
            bool have_spec = false;
            if (intralist_pool_handoff) {
                spec = {0u, uint16_t(mips), 0u, uint16_t(layers), 0u, 0u, 0u, 0u, img_aspects};
                have_spec = true;
            } else if (is_enhanced) {
                have_spec = RuntimeInvariants::decode_enhanced_subresource_range(
                    mips, layers, img_aspects, c->first_mip, c->mip_count, c->first_layer, c->layer_count,
                    c->first_plane, c->plane_count, spec);
            } else {
                spec = {0u, uint16_t(mips), 0u, uint16_t(layers), 0u, 0u, 0u, 0u, img_aspects};
                have_spec = true;
            }
            if (have_spec) {
                const bool is_combined_ds = (img_aspects & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) ==
                                            (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
                const bool partial_ds_plane = is_combined_ds && (spec.aspects != img_aspects);
                // Without VK_KHR_separate_depth_stencil_layouts, a VkImageMemoryBarrier2 on a depth+stencil image
                // must name DEPTH|STENCIL, which with oldLayout=UNDEFINED would destroy the untouched plane. When
                // only one plane is discarded on an already-active image (not switching from an overlapping peer),
                // skip the layout transition and rely on per-aspect LOAD_OP_DONT_CARE + memory ordering instead.
                // Only physically aliased images (or an intralist RT-pool switch) require an UNDEFINED -> GENERAL
                // layout transition to re-initialize shared VkDeviceMemory metadata. Dedicated non-aliased images are
                // already permanently in GENERAL layout, so DISCARD only needs per-subresource LOAD_OP_DONT_CARE and
                // normal memory ordering — skipping queue_alias_handoff_image avoids an ALL_COMMANDS global drain and
                // keeps Close-barrier elision active.
                const bool transition = !partial_ds_plane && (aliased || intralist_pool_handoff);
                const bool zero_fill_case =
                    transition && discard_needs_zero_fill({c->aux, c->access_after, c->sync_before, c->sync_after,
                                                           aliased, img->dxgi_format, img->type, img->mips,
                                                           img->layers, img->samples, img->usage});
                const bool zero_fill = zero_fill_case && discard_zero_fill_enabled();
                if (zero_fill_case && !ctx_.discard_zero_fill_seen.exchange(true, std::memory_order_relaxed))
                    DIAG_ALWAYS(gpu_device,
                                "type=discard_zero_fill width=%u height=%u enabled=%d rt_pool=%d placed=%u guest_va=0x%llx",
                                img->width, img->height, int(zero_fill), int(img->rt_pool_shared_memory),
                                img->placed_owner.load(std::memory_order_relaxed),
                                static_cast<unsigned long long>(img->guest_va));
                if (transition) {
                    queue_alias_handoff_image(img, spec.base_mip, spec.mip_count, spec.base_layer, spec.layer_count,
                                              spec.aspects, zero_fill);
                }
                if (zero_fill) {
                    // The zeros are the contents now: a render pass must load them, not treat them as discarded.
                    clear_discarded_attachment(img);
                } else {
                    note_discarded_attachment(img, spec.base_mip, spec.mip_count, spec.base_layer, spec.layer_count,
                                              spec.aspects);
                }
                note_pool_access(img, Recording::Segment::PoolAccessEvent::Kind::Discard, "Barrier.Handoff");
            }
        }
        if (pb_.pending)
            ++tel_coalesced_;
        pb_.pending = true;
        pb_.has_image_barrier = true;
        pb_.has_alias_handoff = true;
        pb_.dst_domains = kDomAll;
        if (__builtin_expect(uav_barrier_elision_, 1)) {
            pb_uav_has_write_src_ = true;
            pb_uav_overflow_ = true;
        }
        if (is_enhanced) {
            const bool is_split = ((c->sync_before & kEnhSyncSplit) != 0u) || ((c->sync_after & kEnhSyncSplit) != 0u);
            if (is_split) {
                pb_.has_generic = true;
                pb_.enh_had_split = true;
                return;
            }
            pb_.has_enhanced_texture = true;
        }
        return;
    }

    // Case A: Non-discard, non-alias-handoff Enhanced Texture barrier (including routine RT->SRV / DSV->SRV / UAV->SRV
    // transitions on has_aliased_backing() RT-pool images, which keep VK_IMAGE_LAYOUT_GENERAL and do not transfer
    // physical memory to another image). A VkImage cannot target an indirect argument VkBuffer, so valid non-split
    // texture barriers stay off the full/generic fallback and preserve narrow compute / indirect disjoint elision.
    if (is_enhanced) {
        const bool is_split = ((c->sync_before & kEnhSyncSplit) != 0u) || ((c->sync_after & kEnhSyncSplit) != 0u);
        const bool unknown_bits = ((c->sync_before & ~(kEnhSyncKnown | kEnhSyncSplit)) != 0u) ||
                                  ((c->sync_after & ~(kEnhSyncKnown | kEnhSyncSplit)) != 0u) ||
                                  ((c->access_before & ~kEnhAccessKnown) != 0u) ||
                                  ((c->access_after & ~kEnhAccessKnown) != 0u);
        if (!is_split && !unknown_bits &&
            is_enh_barrier_noop(c->sync_before, c->sync_after, c->access_before, c->access_after, false)) {
            ++tel_coalesced_;
            return;
        }
        if (pb_.pending)
            ++tel_coalesced_;
        pb_.pending = true;
        pb_.has_image_barrier = true;
        if (__builtin_expect(uav_barrier_elision_, 1) &&
            (c->access_before == 0u || (c->access_before & ~kEnhAccessReadOnly) != 0u))
            pb_uav_has_write_src_ = true;
        if (is_split) {
            pb_.has_generic = true;
            pb_.enh_had_split = true;
            pb_.dst_domains = kDomAll;
            if (__builtin_expect(uav_barrier_elision_, 1))
                pb_uav_overflow_ = true;
            return;
        }
        if (unknown_bits) {
            pb_.has_generic = true;
            pb_.dst_domains = kDomAll;
            if (__builtin_expect(uav_barrier_elision_, 1))
                pb_uav_overflow_ = true;
            return;
        }
        pb_.has_enhanced_texture = true;
        pb_.dst_domains |= map_enh_sync_to_domains(c->sync_after, c->access_after);
        if (__builtin_expect(uav_barrier_elision_, 1)) {
            const bool img_alias_safe =
                c->image && !c->image->twin_of &&
                (!c->image->has_aliased_backing() ||
                 (c->image->rt_pool_planned && c->image->memory != VK_NULL_HANDLE && c->image->memory_bytes != 0u));
            if (!img_alias_safe || !pb_uav_images_.add(c->image))
                pb_uav_overflow_ = true;
        }
        return;
    }
    if (pb_.pending)
        ++tel_coalesced_;
    pb_.pending = true;
    pb_.has_image_barrier = true;
    pb_.dst_domains = kDomAll;
    if (__builtin_expect(uav_barrier_elision_, 1)) {
        pb_uav_has_write_src_ = true;
        pb_uav_overflow_ = true;
    }
    // Legacy image transition (split barriers with non-zero flags route to generic producer->consumer path).
    if (c->aux == 0u && c->access_before == 0u) {
        VkPipelineStageFlags2 ss = 0, ds = 0;
        VkAccessFlags2 sa = 0, da = 0;
        const bool nrt = ctx_.supports_native_rt();
        if (map_d3d12_state(c->layout_before, true, compute_family_, nrt, ss, sa) &&
            map_d3d12_state(c->layout_after, false, compute_family_, nrt, ds, da)) {
            pb_.has_legacy_transition = true;
            pb_.legacy_src_stage |= ss;
            pb_.legacy_src_access |= sa;
            pb_.legacy_dst_stage |= ds;
            pb_.legacy_dst_access |= da;
            if (c->layout_before & 0x4u)
                pb_.legacy_src_has_rt = true;
            return;
        }
    }
    pb_.has_generic = true;
}
void Translator::emit_pending_handoffs(VkPipelineStageFlags2 extra_ss, VkAccessFlags2 extra_sa,
                                       VkPipelineStageFlags2 extra_ds, VkAccessFlags2 extra_da) {
    if (pending_handoff_images_.empty())
        return;
    if (__builtin_expect(rendering_, 0)) {
        // A clear may not be recorded inside rendering (nor a layout transition): only the zero-fill case ends it here.
        for (const PendingHandoffImage& ph : pending_handoff_images_)
            if (ph.zero_fill) {
                end_rendering();
                break;
            }
    }
    // Drop earlier same-image transitions strictly superseded by a later covering transition on the same image
    // (when no overlapping peer intervenes between them). Reuse Translator scratch vectors to avoid per-flush
    // heap allocations on gfxSubrender.
    const size_t n = pending_handoff_images_.size();
    handoff_keep_.assign(n, 1u);
    auto& keep = handoff_keep_;
    auto ranges_overlap = [](const VkImageSubresourceRange& a, const VkImageSubresourceRange& b) noexcept {
        return (a.aspectMask & b.aspectMask) != 0u &&
               subresource_ranges_overlap(a.baseMipLevel, a.levelCount, a.baseArrayLayer, a.layerCount, b.baseMipLevel,
                                          b.levelCount, b.baseArrayLayer, b.layerCount);
    };
    auto range_covers = [](const VkImageSubresourceRange& outer, const VkImageSubresourceRange& inner) noexcept {
        return (outer.aspectMask & inner.aspectMask) == inner.aspectMask &&
               subresource_range_covers(outer.baseMipLevel, outer.levelCount, outer.baseArrayLayer, outer.layerCount,
                                        inner.baseMipLevel, inner.levelCount, inner.baseArrayLayer, inner.layerCount);
    };
    for (size_t i = 0; i < n; ++i) {
        const PendingHandoffImage& cur = pending_handoff_images_[i];
        for (size_t j = i + 1; j < n; ++j) {
            PendingHandoffImage& later = pending_handoff_images_[j];
            if (cur.image == later.image) {
                if (range_covers(later.barrier.subresourceRange, cur.barrier.subresourceRange)) {
                    later.zero_fill |= cur.zero_fill; // the covering transition clears in its place
                    keep[i] = 0u;
                    break;
                }
            } else if (images_may_alias(cur.image, later.image)) {
                break;
            }
        }
    }

    // Memory aliasing: combine the image-stage global memory barrier (making writes/reads through any overlapping
    // aliased peer A on the same VkDeviceMemory available, plus any folded `extra_*` dependency) with each
    // non-overlapping batch of UNDEFINED -> GENERAL image layout transitions into ONE `vkCmdPipelineBarrier2` call
    // (avoiding a double GPU drain 36x/frame). Narrow `ALL_GRAPHICS` to actual image-touching graphics stages so
    // alias handoffs never stall `DRAW_INDIRECT` (FE WFI) or `VERTEX_INPUT`/`INDEX_INPUT`, while still serializing
    // overlapping transitions across separate `vkCmdPipelineBarrier2` waves.
    VkPipelineStageFlags2 img_stages = 0;
    VkAccessFlags2 img_write = 0, img_rw = 0;
    ctx_.fixup_image_barrier_masks(img_stages, img_write, img_rw);
    if (!conservative_barriers_) {
        constexpr VkPipelineStageFlags2 kImageOnlyGfxStages =
            kGraphicsShaderStages | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        img_stages = (img_stages & ~VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT) | kImageOnlyGfxStages;
        if (compute_family_) {
            img_stages &= ~kGfxOnlyStages;
            img_write &= ~kGfxOnlyAccess;
            img_rw &= ~kGfxOnlyAccess;
        }
    }
    VkMemoryBarrier2 first_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    first_mb.srcStageMask = img_stages | extra_ss;
    first_mb.srcAccessMask = img_write | extra_sa;
    first_mb.dstStageMask = img_stages | extra_ds;
    first_mb.dstAccessMask = img_rw | extra_da;
    VkMemoryBarrier2 repeat_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    repeat_mb.srcStageMask = img_stages;
    repeat_mb.srcAccessMask = img_write;
    repeat_mb.dstStageMask = img_stages;
    repeat_mb.dstAccessMask = img_rw;

    handoff_batch_meta_.clear();
    handoff_batch_ibs_.clear();
    if (handoff_batch_meta_.capacity() < n)
        handoff_batch_meta_.reserve(n);
    if (handoff_batch_ibs_.capacity() < n)
        handoff_batch_ibs_.reserve(n);
    auto& batch_meta = handoff_batch_meta_;
    auto& batch_ibs = handoff_batch_ibs_;
    bool emitted_first = false;
    auto flush_batch = [&]() {
        if (batch_ibs.empty())
            return;
        // Vulkan Synchronization2 memory-aliasing order: each barrier entry in one VkDependencyInfo is independent, so
        // the VkMemoryBarrier2 making prior aliased peer writes (or Wave N's layout transition) available MUST be
        // submitted in its own preceding vkCmdPipelineBarrier2 before the UNDEFINED -> GENERAL image layout
        // transitions in `batch_ibs`.
        const VkMemoryBarrier2& mb = emitted_first ? repeat_mb : first_mb;
        emitted_first = true;
        VkDependencyInfo mem_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        mem_dep.memoryBarrierCount = 1;
        mem_dep.pMemoryBarriers = &mb;
        record_cmd(vkCmdPipelineBarrier2, &mem_dep);
        VkDependencyInfo img_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        img_dep.imageMemoryBarrierCount = uint32_t(batch_ibs.size());
        img_dep.pImageMemoryBarriers = batch_ibs.data();
        record_cmd(vkCmdPipelineBarrier2, &img_dep);
        // Zero-fill (discard_needs_zero_fill): the transition's second scope holds the transfer stages, so the clear
        // follows it; the dependency after it hands the zeros to every later image access.
        bool zero_filled = false;
        for (const PendingHandoffImage* pm : batch_meta) {
            if (!pm->zero_fill)
                continue;
            const VkClearColorValue zero{};
            record_cmd(vkCmdClearColorImage, pm->barrier.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1u,
                       &pm->barrier.subresourceRange);
            zero_filled = true;
        }
        if (zero_filled)
            record_cmd(dependency, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, img_stages, img_rw);
        tel_alias_handoff_undef_ += batch_ibs.size();
        // An emitted UNDEFINED -> GENERAL image layout transition mutates image layout state (not a pure memory
        // barrier), so finish_segment_cb_content() must never elide this segment even when !rt_pool_shared_memory.
        seg_cb_content_ |= Recording::kSegCbOther;
        note_segment_pass();
        for (const PendingHandoffImage* pm : batch_meta) {
            if (!pm->image)
                continue;
            if (pm->image->rt_pool_shared_memory) {
                rec_->segments[seg_idx_].emitted_pool_handoffs.push_back({pm->image, pm->full_image});
                invalidate_twin_depth_seed_for_handoff(pm->image);
            } else if (pm->image->dxgi_format == 118u &&
                       (pm->barrier.subresourceRange.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0u) {
                invalidate_twin_depth_seed_for_handoff(pm->image);
            }
        }
        batch_meta.clear();
        batch_ibs.clear();
    };

    for (size_t i = 0; i < n; ++i) {
        if (!keep[i])
            continue;
        PendingHandoffImage& ph = pending_handoff_images_[i];
        bool overlaps_batch = false;
        for (const PendingHandoffImage* prev : batch_meta) {
            if (prev->image == ph.image) {
                if (ranges_overlap(prev->barrier.subresourceRange, ph.barrier.subresourceRange)) {
                    overlaps_batch = true;
                    break;
                }
            } else if (images_may_alias(prev->image, ph.image)) {
                overlaps_batch = true;
                break;
            }
        }
        if (overlaps_batch)
            flush_batch();
        VkImageMemoryBarrier2 ib = ph.barrier;
        ib.srcStageMask = img_stages;
        ib.srcAccessMask = img_write;
        ib.dstStageMask = img_stages;
        ib.dstAccessMask = img_rw;
        batch_meta.push_back(&ph);
        batch_ibs.push_back(ib);
    }
    flush_batch();
    if (__builtin_expect(!emitted_first && (extra_ss != 0 || extra_ds != 0), 0)) {
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &first_mb;
        record_cmd(vkCmdPipelineBarrier2, &dep);
    }
    pending_handoff_images_.clear();
}

void Translator::flush_pending_handoffs_only(const ConsumerInfo& /*ci*/) {
    if (pending_handoff_images_.empty())
        return;
    if (__builtin_expect(!cb_open_, 0))
        ensure_cb_open();
    emit_pending_handoffs();
    seg_cb_content_ |= Recording::kSegCbBarrier;
}
void Translator::order_attachments(Image* const* needed, uint32_t needed_count) {
    if (stored_count_ == 0 && !stored_overflow_)
        return;
    bool overlap = stored_overflow_;
    for (uint32_t i = 0; !overlap && i < needed_count; ++i)
        for (uint32_t j = 0; j < stored_count_; ++j)
            if (stored_images_[j] == needed[i]) {
                overlap = true;
                break;
            }
    if (!overlap)
        return;
    VkPipelineStageFlags2 src_stages = 0, dst_stages = 0;
    VkAccessFlags2 src_access = 0, dst_access = 0;
    if (stored_had_depth_ || conservative_barriers_) {
        src_stages = dst_stages =
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
        src_access = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        dst_access = src_access | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
    }
    if (stored_had_color_ || conservative_barriers_) {
        src_stages |= VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        src_access |= VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    }
    if (stored_had_transfer_clear_) {
        src_stages |= VK_PIPELINE_STAGE_2_CLEAR_BIT;
        src_access |= VK_ACCESS_2_TRANSFER_WRITE_BIT;
    }
    // Retire the whole stored set, including images outside this pass. A stored color image can next be
    // loaded, written, or cleared by vkCmdClearColorImage. Depth/stencil clears use rendering attachments.
    if (stored_had_color_ || stored_had_transfer_clear_ || conservative_barriers_) {
        dst_stages |= VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT;
        dst_access |= VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                      VK_ACCESS_2_TRANSFER_WRITE_BIT;
    }
    emit_dep(src_stages, src_access, dst_stages, dst_access);
    stored_count_ = 0;
    stored_overflow_ = false;
    stored_had_color_ = false;
    stored_had_depth_ = false;
    stored_had_transfer_clear_ = false;
}

bool Translator::pending_clears_all_fold_for_current_targets() const noexcept {
    if (!pending_clear_count_)
        return false;
    VkExtent2D ext{~0u, ~0u};
    uint32_t layers = ~0u;
    ImageView* rtv_views[8] = {};
    ImageView* dsv_view = nullptr;
    for (uint32_t i = 0; i < st_.rtv_count && i < 8u; ++i) {
        if (st_.rtvs[i].descriptor_kind() == DescriptorKind::Rtv) {
            ImageView* v = ctx_.views().lookup(st_.rtvs[i].payload);
            if (!v)
                return false;
            rtv_views[i] = v;
            const VkExtent2D e{std::max(1u, v->image->width >> v->key.base_mip),
                               std::max(1u, v->image->height >> v->key.base_mip)};
            ext = {std::min(ext.width, e.width), std::min(ext.height, e.height)};
            layers = std::min(layers, v->key.layer_count);
        }
    }
    if (st_.has_dsv) {
        if (st_.dsv.descriptor_kind() != DescriptorKind::Dsv)
            return false;
        dsv_view = ctx_.views().lookup(st_.dsv.payload);
        if (!dsv_view)
            return false;
        const VkExtent2D e{std::max(1u, dsv_view->image->width >> dsv_view->key.base_mip),
                           std::max(1u, dsv_view->image->height >> dsv_view->key.base_mip)};
        ext = {std::min(ext.width, e.width), std::min(ext.height, e.height)};
        layers = std::min(layers, dsv_view->key.layer_count);
    }
    if (layers == ~0u)
        return false;
    const uint32_t dsv_flags = st_.has_dsv ? (st_.dsv.flags & kDsvFlagMask) : 0u;
    for (uint32_t p = 0; p < pending_clear_count_; ++p) {
        const PendingClear& pc = pending_clears_[p];
        const VkExtent2D pe{std::max(1u, pc.view->image->width >> pc.view->key.base_mip),
                            std::max(1u, pc.view->image->height >> pc.view->key.base_mip)};
        if (pe.width != ext.width || pe.height != ext.height || pc.view->key.layer_count != layers)
            return false;
        bool match = false;
        if (!pc.is_dsv) {
            for (uint32_t i = 0; i < st_.rtv_count && i < 8u; ++i)
                if (rtv_views[i] == pc.view)
                    match = true;
        } else if (dsv_view == pc.view && (!pc.clear_depth || !(dsv_flags & kDsvFlagReadOnlyDepth)) &&
                   (!pc.clear_stencil || !(dsv_flags & kDsvFlagReadOnlyStencil))) {
            match = true;
        }
        if (!match)
            return false;
    }
    return true;
}

void Translator::order_copy(const CopyTouch* touches, uint32_t n) {
    bool hazard = copy_touch_overflow_;
    for (uint32_t i = 0; i < copy_touch_count_ && !hazard; ++i)
        for (uint32_t j = 0; j < n && !hazard; ++j) {
            const CopyTouch &a = copy_touches_[i], &b = touches[j];
            hazard = a.object == b.object && a.lo < b.hi && b.lo < a.hi && (a.write || b.write);
        }
    if (hazard) {
        emit_dep(VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
        forget_copies();
        ++stats_.barriers_emitted;
    }
    for (uint32_t j = 0; j < n; ++j) {
        if (copy_touch_count_ == kCopyTouches) {
            copy_touch_overflow_ = true;
            break;
        }
        copy_touches_[copy_touch_count_++] = touches[j];
    }
}
void Translator::alias_event_slow(Image* img, Recording::AliasEvent::Kind kind, const char* what,
                                  Image::AliasRegion region) {
    if (__builtin_expect(placed_census_enabled(), 0))
        ctx_.placed_census().on_exposure(*img, kCensusExpAliasBarrier);
    if (__builtin_expect(img->rt_pool_planned, 0)) {
        if (__builtin_expect(ctx_.checking_mode(), 0)) {
            if (kind == Recording::AliasEvent::Read)
                note_pool_access(img, Recording::Segment::PoolAccessEvent::Kind::Read, what);
            else if (kind == Recording::AliasEvent::Init || kind == Recording::AliasEvent::Write)
                note_pool_access(img, Recording::Segment::PoolAccessEvent::Kind::WriteInit, what);
        }
        return;
    }
    if (__builtin_expect(img->placed_owner.load(std::memory_order_relaxed), 0))
        rec_->segments[seg_idx_].alias_events.push_back({kind, img, what, region, alias_order_seq_++});
}

void Translator::refresh_twin_layout_slots_slow(const RootLayout* bound) noexcept {
    twin_layout_unbounded_ = false;
    twin_layout_slots_ = bound ? bounded_table_uav_slots(*bound, twin_layout_unbounded_) : TableUavSlots{};
    twin_layout_ = bound;
}
bool Translator::note_intralist_pool_handoff_slow(const Image* img) {
    bool had_overlap = false;
    size_t w = 0;
    for (size_t i = 0; i < seen_shared_pool_imgs_.size(); ++i) {
        const Image* prev = seen_shared_pool_imgs_[i];
        if (prev == img)
            return false;
        if (images_may_alias(prev, img)) {
            had_overlap = true;
            continue;
        }
        seen_shared_pool_imgs_[w++] = prev;
    }
    seen_shared_pool_imgs_.resize(w);
    seen_shared_pool_imgs_.push_back(img);
    if (had_overlap) {
        // Re-scan graphics UAV slots on the next draw so an unchanged UAV table still triggers a handoff if a
        // pooled image it binds was displaced by an overlapping peer in between.
        gfx_uav_dirty_ = true;
        gfx_uav_scanned_seg_gen_ = 0;
    }
    return had_overlap;
}

bool Translator::aliases_bound_render_target_slow(const Image* img) const noexcept {
    if (rendering_) {
        for (uint32_t i = 0; i < active_rtv_count_; ++i)
            if (active_rtvs_[i] && active_rtvs_[i]->image && active_rtvs_[i]->image != img &&
                images_may_alias(active_rtvs_[i]->image, img))
                return true;
        if (active_dsv_ && active_dsv_->image && active_dsv_->image != img && images_may_alias(active_dsv_->image, img))
            return true;
        if (!st_.targets_changed)
            return false;
    }
    for (uint32_t i = 0; i < st_.rtv_count; ++i) {
        if (st_.rtvs[i].descriptor_kind() == DescriptorKind::Rtv) {
            if (ImageView* v = ctx_.views().lookup(st_.rtvs[i].payload);
                v && v->image && v->image != img && images_may_alias(v->image, img))
                return true;
        }
    }
    if (st_.has_dsv && st_.dsv.descriptor_kind() == DescriptorKind::Dsv) {
        if (ImageView* v = ctx_.views().lookup(st_.dsv.payload);
            v && v->image && v->image != img && images_may_alias(v->image, img))
            return true;
    }
    return false;
}

void Translator::trigger_intralist_pool_handoff_slow(Image* img, uint8_t immediate_flush_domains) {
    if (!note_intralist_pool_handoff_slow(img))
        return;
    if (__builtin_expect(pending_twin_count_ != 0, 0))
        flush_pending_twins_for_image(img);
    end_rendering();
    if (pending_clear_count_)
        flush_pending_clears();
    queue_alias_handoff_image(img);
    pb_.pending = true;
    pb_.has_image_barrier = true;
    pb_.has_alias_handoff = true;
    if (immediate_flush_domains != 0)
        flush_barrier(ConsumerInfo{.domains = immediate_flush_domains});
}

void Translator::queue_alias_handoff_image(Image* img) {
    if (!img || !img->image)
        return;
    queue_alias_handoff_image(img, 0u, img->mips, 0u, img->layers, uint8_t(img->aspects));
}

void Translator::queue_alias_handoff_image(Image* img, uint32_t base_mip, uint32_t mip_count, uint32_t base_layer,
                                           uint32_t layer_count, uint8_t aspect_mask, bool zero_fill) {
    if (!img || !img->image || !mip_count || !layer_count || !aspect_mask)
        return;
    const uint32_t mips = std::max(1u, img->mips);
    const uint32_t layers = std::max(1u, img->layers);
    const uint32_t bm = std::min(base_mip, mips - 1u);
    const uint32_t mc = std::min(mip_count, mips - bm);
    const uint32_t bl = std::min(base_layer, layers - 1u);
    const uint32_t lc = std::min(layer_count, layers - bl);
    const VkImageAspectFlags asp = VkImageAspectFlags(aspect_mask) & img->aspects;
    if (!mc || !lc || !asp)
        return;
    VkImageSubresourceRange sr{};
    sr.aspectMask = asp;
    sr.baseMipLevel = bm;
    sr.levelCount = mc;
    sr.baseArrayLayer = bl;
    sr.layerCount = lc;
    const bool full_image = (bm == 0u && mc == mips && bl == 0u && lc == layers && asp == img->aspects);
    VkImageMemoryBarrier2 ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    ib.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    ib.image = img->image;
    ib.subresourceRange = sr;
    // Deduplicate ONLY against an adjacent identical trailing entry so `A -> B -> A` ordering is never lost.
    if (!pending_handoff_images_.empty()) {
        PendingHandoffImage& tail = pending_handoff_images_.back();
        if (tail.image == img && tail.barrier.subresourceRange.aspectMask == sr.aspectMask &&
            tail.barrier.subresourceRange.baseMipLevel == sr.baseMipLevel &&
            tail.barrier.subresourceRange.levelCount == sr.levelCount &&
            tail.barrier.subresourceRange.baseArrayLayer == sr.baseArrayLayer &&
            tail.barrier.subresourceRange.layerCount == sr.layerCount) {
            tail.zero_fill |= zero_fill;
            return;
        }
    }
    pending_handoff_images_.push_back({img, ib, full_image, zero_fill});
}

void Translator::note_discarded_attachment(const Image* img, uint16_t base_mip, uint16_t mip_count, uint16_t base_layer,
                                           uint16_t layer_count, uint8_t aspects) noexcept {
    if (!img || !aspects || !mip_count || !layer_count)
        return;
    if (rendering_) {
        for (uint32_t i = 0; i < active_rtv_count_; ++i) {
            if (active_rtvs_[i] && active_rtvs_[i]->image == img &&
                subresource_ranges_overlap(base_mip, mip_count, base_layer, layer_count, active_rtvs_[i]->key.base_mip,
                                           std::max(1u, active_rtvs_[i]->key.mip_count),
                                           active_rtvs_[i]->key.base_layer,
                                           std::max(1u, active_rtvs_[i]->key.layer_count)))
                return;
        }
        if (active_dsv_ && active_dsv_->image == img &&
            subresource_ranges_overlap(base_mip, mip_count, base_layer, layer_count, active_dsv_->key.base_mip,
                                       std::max(1u, active_dsv_->key.mip_count), active_dsv_->key.base_layer,
                                       std::max(1u, active_dsv_->key.layer_count)))
            return;
    }
    for (uint32_t i = 0; i < discarded_att_count_; ++i) {
        DiscardedAtt& d = discarded_att_[i];
        if (d.image == img && d.base_mip == base_mip && d.mip_count == mip_count && d.base_layer == base_layer &&
            d.layer_count == layer_count) {
            d.aspects |= aspects;
            return;
        }
    }
    if (discarded_att_count_ == kMaxDiscardedAtt) {
        std::memmove(discarded_att_, discarded_att_ + 1, (kMaxDiscardedAtt - 1) * sizeof(DiscardedAtt));
        --discarded_att_count_;
    }
    discarded_att_[discarded_att_count_++] = {img, base_mip, mip_count, base_layer, layer_count, aspects};
}

bool Translator::consume_discarded_attachment_slow(const ImageView* view, uint8_t aspect_bit) noexcept {
    if (!view || !view->image || !aspect_bit)
        return false;
    const Image* img = view->image;
    const uint32_t vm0 = view->key.base_mip;
    const uint32_t vmc = std::max(1u, view->key.mip_count);
    const uint32_t vl0 = view->key.base_layer;
    const uint32_t vlc = std::max(1u, view->key.layer_count);
    bool covered = false;
    for (uint32_t i = 0; i < discarded_att_count_; ++i) {
        const DiscardedAtt& d = discarded_att_[i];
        if (d.image == img && (d.aspects & aspect_bit) != 0 &&
            subresource_range_covers(d.base_mip, d.mip_count, d.base_layer, d.layer_count, vm0, vmc, vl0, vlc)) {
            covered = true;
            break;
        }
    }
    // Invalidate every overlapping discard entry for this writable aspect even when coverage is too narrow for
    // LOAD_OP_DONT_CARE (a wider writable pass choosing LOAD still writes the overlapping subresource, so a later
    // narrow pass must not select DONT_CARE and lose those intervening writes).
    clear_discarded_attachment_slow(img, vm0, vmc, vl0, vlc, aspect_bit);
    return covered;
}

void Translator::clear_discarded_attachment_slow(const Image* img, uint32_t base_mip, uint32_t mip_count,
                                                 uint32_t base_layer, uint32_t layer_count, uint8_t aspects) noexcept {
    if (!img || !aspects || !mip_count || !layer_count)
        return;
    for (uint32_t i = 0; i < discarded_att_count_;) {
        DiscardedAtt& d = discarded_att_[i];
        if (d.image == img && (d.aspects & aspects) != 0 &&
            subresource_ranges_overlap(d.base_mip, d.mip_count, d.base_layer, d.layer_count, base_mip, mip_count,
                                       base_layer, layer_count)) {
            d.aspects &= static_cast<uint8_t>(~aspects);
            if (d.aspects == 0) {
                discarded_att_[i] = discarded_att_[--discarded_att_count_];
                continue;
            }
        }
        ++i;
    }
}

void Translator::sync_before_copy_slow() {
    emit_dep(VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
             VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
    marker_written_ = false;
    written_marker_count_ = 0;
    written_marker_overflow_ = false;
    ++tel_narrow_;
}

void Translator::record_stored(Image* img, bool transfer_clear) {
    if (stored_count_ == 0 && !stored_overflow_) {
        stored_had_color_ = false;
        stored_had_depth_ = false;
    }
    if (transfer_clear)
        stored_had_transfer_clear_ = true;
    else if (img && (img->aspects & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0)
        stored_had_depth_ = true;
    else
        stored_had_color_ = true;
    if (stored_overflow_)
        return;
    for (uint32_t i = 0; i < stored_count_; ++i)
        if (stored_images_[i] == img)
            return;
    if (stored_count_ < 16)
        stored_images_[stored_count_++] = img;
    else
        stored_overflow_ = true;
}

void Translator::note_same_cl_guest_write(uint64_t guest_va, uint64_t bytes) {
    same_cl_write_ranges_.add(guest_va, bytes);
    ctx_.descriptor_heaps().note_gpu_write_range(guest_va, bytes);
}

} // namespace host::gfx::xlat_detail
