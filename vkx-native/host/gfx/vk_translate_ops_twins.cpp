// One-way (colour twin -> depth/stencil) storage-twin orchestration for tiled lighting (#24560
// CS_GenerateMaterialMasks and #24561 CS_MaterialTilesInitial). Every other depth-UAV compute shader is natively
// lowered (vk_translate_ops_lowering.cpp); any unexpected depth-UAV shader or invariant violation stops loudly.

#include <cinttypes>

#include "diag/diag.h"
#include "gfx/vk_translate_internal.h"

namespace host::gfx::xlat_detail {

[[noreturn]] void Translator::stop_unsupported_depth_uav(const void* pso, uint64_t prog_hash, const Image* depth_img,
                                                         const ImageView* depth_view, bool indirect,
                                                         const char* reason) {
    const std::string desc = pso ? describe_pipeline(pso) : "null";
    const char* aspect = (depth_view && depth_view->key.aspect == VK_IMAGE_ASPECT_STENCIL_BIT) ? "stencil" : "depth";
    DIAG_STOP(gpu_depth_uav_unsupported, host::kUnimplementedExitCode,
              "hash=%#" PRIx64 " pso=%s dxgi=%u vk_format=%d aspect=%s mips=%u+%u layers=%u+%u indirect=%u reason=%s",
              prog_hash, desc.c_str(), depth_img ? depth_img->dxgi_format : 0u, depth_img ? int(depth_img->format) : 0,
              aspect, depth_view ? depth_view->key.base_mip : 0u, depth_view ? depth_view->key.mip_count : 0u,
              depth_view ? depth_view->key.base_layer : 0u, depth_view ? depth_view->key.layer_count : 0u,
              unsigned(indirect), reason ? reason : "unknown");
}

[[noreturn]] void Translator::stop_unsupported_depth_uav_index(const void* pso, uint64_t prog_hash, uint32_t heap_index,
                                                               bool indirect, const char* reason) {
    uint32_t dxgi = 0;
    int vk_fmt = 0;
    const char* aspect = "depth";
    uint32_t base_mip = 0, mip_count = 0, base_layer = 0, layer_count = 0;
    ctx_.descriptor_heaps().with_owner(heap_index, [&](void* raw) {
        auto* dv = static_cast<ImageView*>(raw);
        if (dv && dv->image) {
            dxgi = dv->image->dxgi_format;
            vk_fmt = int(dv->image->format);
            aspect = (dv->key.aspect == VK_IMAGE_ASPECT_STENCIL_BIT) ? "stencil" : "depth";
            base_mip = dv->key.base_mip;
            mip_count = dv->key.mip_count;
            base_layer = dv->key.base_layer;
            layer_count = dv->key.layer_count;
        }
    });
    const std::string desc = pso ? describe_pipeline(pso) : "null";
    DIAG_STOP(gpu_depth_uav_unsupported, host::kUnimplementedExitCode,
              "hash=%#" PRIx64 " pso=%s dxgi=%u vk_format=%d aspect=%s mips=%u+%u layers=%u+%u indirect=%u reason=%s",
              prog_hash, desc.c_str(), dxgi, vk_fmt, aspect, base_mip, mip_count, base_layer, layer_count,
              unsigned(indirect), reason ? reason : "unknown");
}

uint32_t Translator::twin_views_of_dispatch(Translator::TwinUse* out, const DispatchShape* shape,
                                            bool has_lowering_fallback, DepthCopyFallbackReason lowering_reason) {
    if (__builtin_expect(st_.pso != trace_pso_, 0))
        refresh_trace_pso();
    const RootLayout* bound_layout = binder_ ? binder_->layout(true) : nullptr;
    const RootLayout* prog_layout = trace_pso_rl_[1];
    if (__builtin_expect(prog_layout != cmp_uav_prog_layout_ || bound_layout != cmp_uav_bound_layout_, 0)) {
        cmp_uav_prog_layout_ = prog_layout;
        cmp_uav_bound_layout_ = bound_layout;
        cmp_uav_layout_unbounded_ =
            (bound_layout &&
             ((bound_layout->flags & kRootHeapDirectlyIndexed) != 0 || layout_has_unbounded_uav(*bound_layout))) ||
            (prog_layout &&
             ((prog_layout->flags & kRootHeapDirectlyIndexed) != 0 || layout_has_unbounded_uav(*prog_layout)));
    }
    bool unknown_write = compute_info_.uav_has_unbounded || cmp_uav_layout_unbounded_;
    const TableUavSlots* slots = &compute_info_.uav_slots;
    if (!slots->known) {
        refresh_twin_layout_slots(bound_layout);
        slots = &twin_layout_slots_;
        unknown_write |= twin_layout_unbounded_;
    }
    if (__builtin_expect(slots->overflow, 0))
        stop_close("a dispatch whose signature has more runs of unordered-access slots than the layer keeps (%llu)",
                   TableUavSlots::kMaxRuns);
    uint32_t disp_groups[3]{};
    bool has_shape_groups = false;
    if (cur_ind_ == nullptr && shape && shape->ok) {
        shape->groups(compute_info_.console_group, disp_groups);
        has_shape_groups = true;
    }
    const bool zero_work =
        has_shape_groups && (!disp_groups[0] || !disp_groups[1] || !disp_groups[2] || compute_info_.wave_groups == 0u);
    // Zero-group direct dispatch executes no GPU work: skip all UAV accounting (`first_use`, `uav_reads`, twin
    // creation, seeding, and writeback scheduling) so a no-op launch never triggers pooled handoffs.
    if (__builtin_expect(zero_work, 0))
        return 0;
    const HeapBinding& heap = binder_->resource_heap();
    const DescriptorHeapStore& heaps = ctx_.descriptor_heaps();
    constexpr size_t kDispReadsInline = 64;
    Recording::UavSlotRead disp_reads_inline[kDispReadsInline];
    size_t disp_reads_n = 0;
    std::vector<Recording::UavSlotRead> disp_reads_extra;
    auto push_disp_read = [&](const uint32_t* word7, uint32_t index) {
        if (__builtin_expect(disp_reads_n < kDispReadsInline, 1))
            disp_reads_inline[disp_reads_n++] = {word7, index};
        else
            disp_reads_extra.push_back({word7, index});
    };
    const uint64_t prog_hash = st_.pso ? pipeline_program_hash(st_.pso) : 0ull;
    uint32_t n = 0;
    for (uint32_t r = 0; r < slots->runs; ++r) {
        const TableUavSlots::Run& run = slots->run[r];
        const uint64_t table = binder_->view_value(true, run.parameter);
        if (!table)
            continue;
        const uint64_t at = table + uint64_t(run.first) * 32, bytes = uint64_t(run.count) * 32;
        if (__builtin_expect(at < heap.game_va || at + bytes > heap.game_va + heap.bytes, 0))
            stop_close("a dispatch whose table at 0x%llx has unordered-access slots (from %llu, %llu of them) past "
                       "the bound descriptor heap",
                       table, run.first, run.count);
        for (uint32_t s = 0; s < run.count; ++s) {
            const auto* word7 = reinterpret_cast<const uint32_t*>(at + uint64_t(s) * 32 + 28);
            const uint32_t index = read_uav_word7_cached(word7);
            push_disp_read(word7, index);
            if (__builtin_expect(!heaps.storage_twin(index), 1))
                continue;
            ImageView* depth_view = nullptr;
            Image* depth_img = nullptr;
            heaps.with_owner(index, [&](void* raw) {
                auto* dv = static_cast<ImageView*>(raw);
                if (dv && dv->image && dv->image->try_retain()) {
                    depth_view = dv;
                    depth_img = dv->image;
                }
            });
            if (!depth_view)
                stop_close("a dispatch names storage view %llu of a depth image that was released", index);
            use_image(depth_img, /*volatile_uav_ref=*/true, /*is_write=*/true);
            depth_img->release();

            // Loud guard: only direct dispatches of #24560 / #24561 on 2D 1-mip 1-layer DXGI 118 may touch a depth
            // UAV; any other shader (including a failed native depth-copy/upscale lowering) stops loudly.
            if (cur_ind_ != nullptr)
                stop_unsupported_depth_uav(st_.pso, prog_hash, depth_img, depth_view, true, "indirect_dispatch");
            if (!is_tiled_lighting_twin_hash(prog_hash)) {
                const char* why =
                    has_lowering_fallback ? depth_copy_fallback_reason_name(lowering_reason) : "unsupported_shader";
                stop_unsupported_depth_uav(st_.pso, prog_hash, depth_img, depth_view, false, why);
            }
            const ViewKey& dk = depth_view->key;
            if (depth_img->dxgi_format != 118u || depth_img->type != VK_IMAGE_TYPE_2D || depth_img->samples != 1u ||
                depth_img->mips != 1u || depth_img->layers != 1u) {
                stop_unsupported_depth_uav(st_.pso, prog_hash, depth_img, depth_view, false,
                                           "unsupported_image_format_or_shape");
            }
            if (dk.empty_mip_range || dk.type != VK_IMAGE_VIEW_TYPE_2D || dk.base_mip != 0u || dk.mip_count != 1u ||
                dk.base_layer != 0u || dk.layer_count != 1u) {
                stop_unsupported_depth_uav(st_.pso, prog_hash, depth_img, depth_view, false, "unsupported_view_range");
            }
            if (prog_hash == kTiledMaterialTilesInitialHash && dk.aspect != VK_IMAGE_ASPECT_DEPTH_BIT) {
                stop_unsupported_depth_uav(st_.pso, prog_hash, depth_img, depth_view, false, "24561_non_depth_aspect");
            }
            if (prog_hash == kTiledMaterialMasksHash) {
                // #24560 (tiled_lighting:CS_GenerateMaterialMasks): group 64x1x1 (8x8 Morton tile),
                // table1+0x40 u52 (param 1, slot 2: depth plane) and table1+0xc0 u53 (param 1, slot 6: stencil plane).
                // Prove full surface coverage and expected output slot before authorizing one-way flush & seeding.
                const bool launch_ok =
                    shape && shape->ok && !shape->by_threads && compute_info_.launch == LaunchLayout::RootRegisters &&
                    (bind_flags_ & kBindRootBeforeSig) == 0 && !binder_->table_form() &&
                    (compute_info_.root_key == 0u || compute_info_.root_key == binder_->bound_key(true)) &&
                    compute_info_.console_group[0] == 64u && compute_info_.console_group[1] == 1u &&
                    compute_info_.console_group[2] == 1u && bound_layout && bound_layout->parameters.size() >= 2u &&
                    bound_layout->parameters[0].parameter_type == 0u &&
                    bound_layout->parameters[1].parameter_type == 0u;
                if (!launch_ok) {
                    stop_unsupported_depth_uav(st_.pso, prog_hash, depth_img, depth_view, false,
                                               "24560_invalid_launch_or_layout");
                }
                constexpr uint64_t kMasksTableBytes = 0xE0ull;
                const uint64_t table1 = binder_->view_value(true, 1u) & RootValues::kValueMask;
                if (!table1 || table1 < heap.game_va || heap.bytes < kMasksTableBytes ||
                    (table1 - heap.game_va) > heap.bytes - kMasksTableBytes ||
                    heaps.is_guest_slot_unwitnessable(table1, kMasksTableBytes)) {
                    stop_unsupported_depth_uav(st_.pso, prog_hash, depth_img, depth_view, false,
                                               "24560_invalid_table1");
                }
                const uint32_t slot_idx = uint32_t(run.first) + s;
                const bool expected_slot =
                    (run.parameter == 1u) && ((dk.aspect == VK_IMAGE_ASPECT_DEPTH_BIT && slot_idx == 2u) ||
                                              (dk.aspect == VK_IMAGE_ASPECT_STENCIL_BIT && slot_idx == 6u));
                if (!expected_slot) {
                    stop_unsupported_depth_uav(st_.pso, prog_hash, depth_img, depth_view, false,
                                               "24560_unexpected_output_slot");
                }
                const bool full_cov = uint64_t(disp_groups[0]) * 8ull >= depth_img->width &&
                                      uint64_t(disp_groups[1]) * 8ull >= depth_img->height && disp_groups[2] >= 1u;
                if (!full_cov) {
                    stop_unsupported_depth_uav(st_.pso, prog_hash, depth_img, depth_view, false,
                                               "24560_partial_coverage");
                }
            }

            if (__builtin_expect(st_.pso != last_twin_diag_pso_ || depth_img != last_twin_diag_img_, 0)) {
                last_twin_diag_pso_ = st_.pso;
                last_twin_diag_img_ = depth_img;
                if (__builtin_expect(claim_twin_diag_once(&ctx_, st_.pso, depth_img), 0))
                    ctx_.note_twin_program(st_.pso, depth_view);
            }
            bool seen = false;
            for (uint32_t k = 0; k < n; ++k)
                seen |= out[k].plane == depth_view;
            if (seen)
                continue;
            if (n == kMaxTwinViews)
                stop_close("a dispatch names more than %llu storage views of depth images", kMaxTwinViews);
            out[n++] = {depth_view, ctx_.twin_view(depth_view)};
        }
    }
    if (__builtin_expect(n && compute_family_, 0)) {
        split_segment(true);
        ensure_cb_open();
    }
    // Attach `has_unknown_image_write` and `uav_reads` AFTER any compute-family segment split so they belong to the
    // segment that actually records the dispatch.
    if (__builtin_expect(unknown_write, 0))
        rec_->segments[seg_idx_].has_unknown_image_write = true;
    for (size_t i = 0; i < disp_reads_n; ++i)
        record_uav_word7_in_segment(disp_reads_inline[i].word7, disp_reads_inline[i].index);
    for (const Recording::UavSlotRead& extra : disp_reads_extra)
        record_uav_word7_in_segment(extra.word7, extra.index);
    return n;
}

void Translator::copy_twins_to_depth(const TwinUse* uses, uint32_t n) {
    bool any_converts = false;
    for (uint32_t i = 0; i < n; ++i)
        any_converts |= uses[i].twin->image->twin_converts;
    const uint32_t span_q = profile_span_begin();
    const VkPipelineStageFlags2 pre_src =
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    const VkAccessFlags2 pre_src_acc =
        VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    const VkPipelineStageFlags2 pre_dst =
        VK_PIPELINE_STAGE_2_COPY_BIT |
        (any_converts ? (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                         VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT)
                      : 0ull);
    const VkAccessFlags2 pre_dst_acc =
        VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT |
        (any_converts ? (VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                         VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)
                      : 0ull);
    emit_dep(pre_src, pre_src_acc, pre_dst, pre_dst_acc);

    uint64_t texels = 0;
    for (uint32_t i = 0; i < n; ++i) {
        Image* twin = uses[i].twin->image;
        Image* depth = twin->twin_of;
        use_image(depth, /*volatile_uav_ref=*/false, /*is_write=*/true);
        use_image(twin);
        texels += uint64_t(depth->width) * depth->height;
        if (twin->twin_converts) {
            convert_twin_to_depth(uses[i]);
        } else {
            VkImageCopy2 region{VK_STRUCTURE_TYPE_IMAGE_COPY_2};
            region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.dstSubresource = {twin->twin_plane, 0, 0, 1};
            region.extent = {depth->width, depth->height, 1};
            VkCopyImageInfo2 info{VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2};
            info.srcImage = twin->image;
            info.dstImage = depth->image;
            info.srcImageLayout = info.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
            info.regionCount = 1;
            info.pRegions = &region;
            record_cmd(vkCmdCopyImage2, &info);
        }
        alias_event(depth, Recording::AliasEvent::Init, "a tiled-lighting dispatch flushing its colour twin into",
                    {0, 1, 0, 1, 0, 0, 0, 0, uint8_t(twin->twin_plane)});
    }

    const VkPipelineStageFlags2 post_src =
        VK_PIPELINE_STAGE_2_COPY_BIT |
        (any_converts ? (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                         VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT)
                      : 0ull);
    const VkAccessFlags2 post_src_acc =
        VK_ACCESS_2_TRANSFER_WRITE_BIT | (any_converts ? VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT : 0ull);
    const VkPipelineStageFlags2 post_dst = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
                                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                           VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    const VkAccessFlags2 post_dst_acc = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT |
                                        VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT |
                                        VK_ACCESS_2_TRANSFER_WRITE_BIT;
    emit_dep(post_src, post_src_acc, post_dst, post_dst_acc);
    if (__builtin_expect(RuntimeInvariants::enabled(), 0))
        inv_seg_meta_.wrote_depth = true;
    stats_.barriers_emitted += 2;
    tel_narrow_ += 2;
    profile_span_end(span_q, Recording::kProfileTwinCopy, texels);
    count_twin_copy(n, texels);
}

void Translator::flush_pending_twins(TwinFlush why, uint8_t op) {
    if (!pending_twin_count_)
        return;
    end_rendering();
    TwinUse uses[kMaxPendingTwins];
    const uint32_t n = pending_twin_count_;
    if (why != TwinFlush::kCount)
        count_twin_flush(why, n, op);
    for (uint32_t i = 0; i < n; ++i)
        uses[i] = pending_twins_[i].use;
    pending_twin_count_ = 0;
    copy_twins_to_depth(uses, n);
}

void Translator::flush_pending_twins_mask(uint32_t mask, TwinFlush why) {
    if (!pending_twin_count_ || !mask)
        return;
    if (why != TwinFlush::kCount)
        count_twin_flush(why, uint32_t(__builtin_popcount(mask & ((1u << pending_twin_count_) - 1u))));
    TwinUse uses[kMaxPendingTwins];
    uint32_t n = 0;
    uint32_t keep = 0;
    for (uint32_t i = 0; i < pending_twin_count_; ++i) {
        if (mask & (1u << i))
            uses[n++] = pending_twins_[i].use;
        else
            pending_twins_[keep++] = pending_twins_[i];
    }
    pending_twin_count_ = keep;
    if (n) {
        end_rendering();
        copy_twins_to_depth(uses, n);
    }
}

void Translator::flush_pending_twins_for_image(const Image* img) {
    if (!pending_twin_count_ || !img)
        return;
    uint32_t mask = 0;
    for (uint32_t i = 0; i < pending_twin_count_; ++i)
        if (images_may_alias(pending_twins_[i].depth, img))
            mask |= (1u << i);
    if (mask)
        flush_pending_twins_mask(mask, TwinFlush::kImageOp);
}

void Translator::flush_aliased_pending_twins() {
    if (!pending_twin_count_)
        return;
    uint32_t mask = 0;
    for (uint32_t i = 0; i < pending_twin_count_; ++i)
        if (pending_twins_[i].depth && pending_twins_[i].depth->has_aliased_backing())
            mask |= (1u << i);
    if (mask)
        flush_pending_twins_mask(mask, TwinFlush::kImageOp);
}

void Translator::note_barrier_for_pending_twins(const CmdBarrier* c) {
    if (!pending_twin_count_)
        return;
    if (unpack_cmd_barrier_kind(c->aux) == CmdBarrierKind::LegacyAliasing)
        flush_pending_twins(TwinFlush::kBarrier);
}

void Translator::note_image_barrier_for_pending_twins(const CmdImageBarrier* c) {
    const bool is_enhanced = (c->aux & 1u) != 0u;
    const bool discard = (c->aux & 2u) != 0u;
    const bool undef_layout = is_enhanced && c->layout_before == 0xFFFFFFFFu;
    uint8_t barrier_aspects = c->image ? uint8_t(c->image->aspects) : 0u;
    if (c->image && is_enhanced) {
        RuntimeInvariants::AliasRegionSpec spec{};
        if (RuntimeInvariants::decode_enhanced_subresource_range(
                std::max(1u, c->image->mips), std::max(1u, c->image->layers), uint8_t(c->image->aspects), c->first_mip,
                c->mip_count, c->first_layer, c->layer_count, c->first_plane, c->plane_count, spec))
            barrier_aspects = spec.aspects;
    }
    if (c->image && (discard || undef_layout) && (barrier_aspects & VK_IMAGE_ASPECT_DEPTH_BIT) != 0u)
        invalidate_twin_depth_seed(c->image);
    if (!pending_twin_count_)
        return;
    if (!c->image) {
        if (discard)
            flush_pending_twins(TwinFlush::kBarrier);
        return;
    }
    const bool shared_memory = c->image->has_aliased_backing();
    uint32_t flush_mask = 0;
    for (uint32_t i = 0; i < pending_twin_count_; ++i) {
        const Image* depth = pending_twins_[i].depth;
        if (!images_may_alias(depth, c->image))
            continue;
        if (discard || depth->dxgi_format == 19u || (shared_memory && depth != c->image))
            flush_mask |= (1u << i);
    }
    if (flush_mask)
        flush_pending_twins_mask(flush_mask, TwinFlush::kBarrier);
}

void Translator::prepare_dispatch_twins(const TwinUse* twins, uint32_t ntwins, bool& out_defer_writeback) {
    out_defer_writeback = false;
    if (!ntwins) {
        if (pending_twin_count_)
            flush_pending_twins(TwinFlush::kDispatch);
        return;
    }

    if (capturing_) {
        if (pending_twin_count_)
            flush_pending_twins(TwinFlush::kCapture);
    } else if (pending_twin_count_) {
        // Keep pending twins on the same tiled-lighting target (#24560 -> #24561); flush any unrelated target.
        uint32_t flush_mask = 0;
        for (uint32_t i = 0; i < pending_twin_count_; ++i) {
            bool same_target = false;
            for (uint32_t t = 0; t < ntwins; ++t)
                if (pending_twins_[i].depth == twins[t].twin->image->twin_of)
                    same_target = true;
            if (!same_target)
                flush_mask |= (1u << i);
        }
        if (flush_mask)
            flush_pending_twins_mask(flush_mask, TwinFlush::kDispatch);
    }

    count_twin_dispatch();
    bool any_reused = false;
    bool any_fresh = false;
    bool any_fresh_converts = false;
    for (uint32_t t = 0; t < ntwins; ++t) {
        Image* twin_img = twins[t].twin->image;
        use_image(twin_img->twin_of);
        use_image(twin_img, /*volatile_uav_ref=*/false, /*is_write=*/true);
        trigger_intralist_pool_handoff(twin_img->twin_of, kDomCompute | kDomTransfer | kDomAttachment);
        bool matched = false;
        for (uint32_t i = 0; i < pending_twin_count_; ++i)
            if (pending_twin_exact_match(pending_twins_[i], twins[t])) {
                matched = true;
                break;
            }
        if (matched) {
            any_reused = true;
        } else {
            any_fresh = true;
            any_fresh_converts |= twin_img->twin_converts;
        }
    }
    if (any_reused && (unbarriered_prods_ & kProdCompute)) {
        emit_compute_dep();
        ++stats_.barriers_emitted;
        ++stats_.compute_barriers;
        ++tel_narrow_;
        ++tel_uav_narrow_;
    }
    if (any_fresh) {
        const uint8_t need_prods =
            uint8_t(kProdCompute | kProdTransfer | (any_fresh_converts ? (kProdGfxShader | kProdDepthAtt) : 0u));
        if (unbarriered_prods_ & need_prods) {
            const VkPipelineStageFlags2 src_stages = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                                     VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT |
                                                     (any_fresh_converts ? VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT : 0ull);
            const VkAccessFlags2 src_access = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT |
                                              (any_fresh_converts ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0ull);
            emit_dep(src_stages, src_access, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                     VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT, 4u);
            ++stats_.barriers_emitted;
            ++tel_narrow_;
        }
    }
    out_defer_writeback = !capturing_;
}

void Translator::finish_dispatch_twins(const TwinUse* twins, uint32_t ntwins, uint64_t prog_hash,
                                       bool defer_writeback) {
    if (!ntwins)
        return;
    if (prog_hash == kTiledMaterialMasksHash || prog_hash == kTiledMaterialTilesInitialHash) {
        const auto kind = (prog_hash == kTiledMaterialMasksHash) ? Recording::Segment::TwinDepthEvent::Kind::Seed24560
                                                                 : Recording::Segment::TwinDepthEvent::Kind::Patch24561;
        const void* pso_entry =
            (kind == Recording::Segment::TwinDepthEvent::Kind::Patch24561) ? pipeline_entry_of(st_.pso) : nullptr;
        for (uint32_t t = 0; t < ntwins; ++t) {
            Image* twin_img = twins[t].twin->image;
            if (twin_img->twin_plane == VK_IMAGE_ASPECT_DEPTH_BIT && twin_img->twin_of)
                rec_->segments[seg_idx_].twin_depth_events.push_back({twin_img->twin_of, pso_entry, prog_hash, kind});
        }
    }
    if (!defer_writeback) {
        count_twin_flush(TwinFlush::kCapture, ntwins);
        copy_twins_to_depth(twins, ntwins);
        return;
    }
    for (uint32_t t = 0; t < ntwins; ++t) {
        bool found = false;
        for (uint32_t i = 0; i < pending_twin_count_; ++i) {
            if (pending_twin_exact_match(pending_twins_[i], twins[t])) {
                pending_twins_[i].use = twins[t];
                found = true;
                break;
            }
        }
        if (!found) {
            if (pending_twin_count_ == kMaxPendingTwins)
                flush_pending_twins(TwinFlush::kCapacity);
            Image* twin_img = twins[t].twin->image;
            pending_twins_[pending_twin_count_++] = PendingTwin{twins[t], twin_img->twin_of, twin_img->twin_plane};
        }
    }
}

void Translator::prepare_graphics_depth_uav_twin(uint32_t heap_index, bool indirect) {
    ImageView* depth_view = nullptr;
    Image* depth_img = nullptr;
    ctx_.descriptor_heaps().with_owner(heap_index, [&](void* raw) {
        auto* dv = static_cast<ImageView*>(raw);
        if (dv && dv->image && dv->image->try_retain()) {
            depth_view = dv;
            depth_img = dv->image;
        }
    });
    const uint64_t ps_hash = st_.pso ? pipeline_ps_hash(st_.pso) : 0ull;
    if (!depth_view || !depth_img ||
        !is_supported_graphics_depth_uav(ps_hash, depth_img->dxgi_format, depth_img->format, depth_img->type,
                                         depth_img->samples, depth_img->mips, depth_img->layers, depth_view->key) ||
        aliases_bound_render_target(depth_img)) {
        if (depth_img)
            depth_img->release();
        stop_unsupported_depth_uav_index(st_.pso, ps_hash, heap_index, indirect, "graphics_uav");
    }

    ImageView* tv = ctx_.twin_view(depth_view);
    Image* twin_img = tv->image;
    use_image(depth_img, /*volatile_uav_ref=*/true, /*is_write=*/true);
    use_image(twin_img, /*volatile_uav_ref=*/false, /*is_write=*/true);
    trigger_intralist_pool_handoff(depth_img, kDomGfxShader | kDomTransfer | kDomAttachment);

    const TwinUse use{depth_view, tv};
    for (uint32_t i = 0; i < pending_twin_count_; ++i) {
        if (pending_twin_exact_match(pending_twins_[i], use)) {
            pending_twins_[i].use = use;
            depth_img->release();
            return;
        }
    }

    // Flush any unrelated pending twins before seeding this DXGI 19 depth plane into its R32_FLOAT colour twin.
    if (pending_twin_count_) {
        uint32_t flush_mask = 0;
        for (uint32_t i = 0; i < pending_twin_count_; ++i)
            if (pending_twins_[i].depth != depth_img)
                flush_mask |= (1u << i);
        if (flush_mask)
            flush_pending_twins_mask(flush_mask, TwinFlush::kDraw);
        if (pending_twin_count_ == kMaxPendingTwins)
            flush_pending_twins(TwinFlush::kCapacity);
    }

    end_rendering();
    ensure_cb_open();
    const VkPipelineStageFlags2 pre_src = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
                                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    const VkAccessFlags2 pre_src_acc =
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    emit_dep(pre_src, pre_src_acc, VK_PIPELINE_STAGE_2_COPY_BIT,
             VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);

    VkImageCopy2 region{VK_STRUCTURE_TYPE_IMAGE_COPY_2};
    region.srcSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
    region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.extent = {depth_img->width, depth_img->height, 1};
    VkCopyImageInfo2 info{VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2};
    info.srcImage = depth_img->image;
    info.dstImage = twin_img->image;
    info.srcImageLayout = info.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
    info.regionCount = 1;
    info.pRegions = &region;
    record_cmd(vkCmdCopyImage2, &info);

    emit_dep(VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
             VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    stats_.barriers_emitted += 2;
    tel_narrow_ += 2;

    pending_twins_[pending_twin_count_++] = PendingTwin{use, depth_img, VK_IMAGE_ASPECT_DEPTH_BIT};
    depth_img->release();
}

// One-way fullscreen draw converting the R16_UNORM twin (read as R16_UINT) into the stand-in D24_UNORM_S8_UINT depth
// plane while leaving stencil completely untouched (LOAD_OP_NONE / STORE_OP_NONE).
void Translator::convert_twin_to_depth(const TwinUse& u) {
    Image* twin = u.twin->image;
    Image* depth = twin->twin_of;
    if (twin->twin_plane != VK_IMAGE_ASPECT_DEPTH_BIT || twin->format != VK_FORMAT_R16_UNORM)
        stop_close("the converting pass into a depth plane from a twin of VkFormat %llu: only R16_UNORM depth twins "
                   "are built",
                   uint64_t(twin->format));
    const VkExtent2D ext{depth->width, depth->height};
    ViewKey steps = u.twin->key;
    steps.format = VK_FORMAT_R16_UINT;
    std::string why;
    ImageView* source_view = ctx_.get_view(twin, steps, why);
    if (!source_view)
        stop_loudly(("the converting pass's integer view of the twin: " + why).c_str(), 0);
    const uint32_t source = ctx_.heap_index(source_view, false);

    ViewKey k = u.plane->key;
    k.aspect = depth->aspects;
    ImageView* target = ctx_.get_view(depth, k, why);
    if (!target)
        stop_loudly(("the converting pass's view of the depth image: " + why).c_str(), 0);
    const VkImageView target_vk = ctx_.ensure_image_view(target);

    VkRenderingAttachmentInfo att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    att.imageView = target_vk;
    att.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingAttachmentInfo stencil = att;
    // Leave stencil untouched (ds.stencilTestEnable = VK_FALSE): LOAD_OP_NONE / STORE_OP_NONE prevents WAW/RAW
    // hazards with the sibling stencil-plane vkCmdCopyImage2 in the same copy_twins_to_depth() flush.
    stencil.loadOp = VK_ATTACHMENT_LOAD_OP_NONE;
    stencil.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
    VkRenderingInfo info{VK_STRUCTURE_TYPE_RENDERING_INFO};
    info.renderArea = {{0, 0}, ext};
    info.layerCount = 1;
    info.pDepthAttachment = &att;
    if (depth->aspects & VK_IMAGE_ASPECT_STENCIL_BIT)
        info.pStencilAttachment = &stencil;
    if (!heaps_bound_)
        bind_descriptor_heaps();
    record_cmd(vkCmdBeginRendering, &info);
    record_cmd(vkCmdBindPipeline, VK_PIPELINE_BIND_POINT_GRAPHICS, ctx_.twin_convert_pipeline(depth->format));
    const VkViewport vp{0, 0, float(ext.width), float(ext.height), 0, 1};
    record_cmd(vkCmdSetViewport, 0, 1, &vp);
    record_cmd(vkCmdSetScissor, 0, 1, &info.renderArea);
    push_data(0, &source, sizeof source);
    record_cmd(vkCmdDraw, 3, 1, 0, 0);
    record_cmd(vkCmdEndRendering);
    forget_bound_state();
}

} // namespace host::gfx::xlat_detail
