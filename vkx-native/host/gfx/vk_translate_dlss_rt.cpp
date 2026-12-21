#include "diag/diag.h"
#include "gfx/vk_translate_internal.h"

namespace host::gfx {

namespace xlat_detail {

void Translator::note_dlss_written_img(Image* img) {
    if (!img)
        return;
    for (Image* existing : dlss_written_imgs_)
        if (existing == img)
            return;
    dlss_written_imgs_.push_back(img);
}

void Translator::note_dlss_written_rtv(const HostDescriptor& rtv) {
    if (rtv.descriptor_kind() != DescriptorKind::Rtv)
        return;
    if (ImageView* v = ctx_.views().lookup(rtv.payload); v && v->image)
        note_dlss_written_img(v->image);
}

// ============================================================================
// Direct call-time RT, DLSS, & RT local shadow unpack ops
// ============================================================================

void Translator::cmd_rt_op(RtOpPayload payload) {
    flush_cs_run_if_active();
    has_rt_or_dlss_ops_ = true;
    const uint32_t this_op = prepare_work_op(CmdOp::RtOp, false, classify_consumer(CmdOp::RtOp));
    flush_pending_clears();
    if (payload.kind == RtOpPayload::Kind::Build && payload.build.postbuild_compact_va != 0) {
        note_same_cl_guest_write(payload.build.postbuild_compact_va, sizeof(uint64_t));
        check_frame_suffix_gpu_write_if_checking(payload.build.postbuild_compact_va, sizeof(uint64_t), "RtPostbuild");
        host_write_follows();
    }
    if (__builtin_expect(ctx_.checking_mode(), 0) && payload.kind == RtOpPayload::Kind::Build) {
        const RtBuildDesc& b = payload.build;
        if (b.postbuild_compact_va != 0)
            note_slot2_access_cold(b.postbuild_compact_va, sizeof(uint64_t));
        if (b.inputs_type == 0u && b.instances_va != 0 && b.num_descs > 0)
            note_slot2_access_cold(b.instances_va, uint64_t(b.num_descs) * 64ull);
        for (const RtGeomDesc& g : b.geoms) {
            if (g.type == 0u) {
                if (g.tri.vertex_start_va != 0 && g.tri.vertex_count > 0) {
                    const uint64_t stride = g.tri.vertex_stride ? g.tri.vertex_stride : 12ull;
                    note_slot2_access_cold(g.tri.vertex_start_va, uint64_t(g.tri.vertex_count) * stride);
                }
                if (g.tri.index_buffer_va != 0 && g.tri.index_count > 0) {
                    const uint64_t ib_bytes =
                        (g.tri.index_format == 53u)
                            ? 12ull
                            : uint64_t(g.tri.index_count) * (g.tri.index_format == 57u ? 2ull : 4ull);
                    note_slot2_access_cold(g.tri.index_buffer_va, ib_bytes);
                }
                if (g.tri.transform3x4_va != 0)
                    note_slot2_access_cold(g.tri.transform3x4_va, 48ull);
            } else if (g.type == 1u && g.aabb.aabb_start_va != 0 && g.aabb.aabb_count > 0) {
                uint64_t aabb_bytes = 0;
                if (rt_aabb_array_bytes(g.aabb.aabb_count, g.aabb.aabb_stride, aabb_bytes) && aabb_bytes > 0)
                    note_slot2_access_cold(g.aabb.aabb_start_va, aabb_bytes);
            }
        }
    }
    rec_->segments[seg_idx_].rt_ops.push_back(std::move(payload));
    if (__builtin_expect(nvperf_ranges_, 0))
        nvperf_note_rt_op_cold();
    split_before_next_work_ = true;
    copy_ran_since_barrier_ = true;
    unbarriered_cs_unknown_ = true;
    if (cb_open_)
        crumb(CmdOp::RtOp);
    else
        trace_submit_work(CmdOp::RtOp);
    finish_work_op(CmdOp::RtOp, this_op);
}

void Translator::cmd_dlss_evaluate(const DlssEvaluateDesc& desc) {
    flush_cs_run_if_active();
    has_rt_or_dlss_ops_ = true;
    pgo_enabled_this_close_ = false;
    const uint32_t this_op = prepare_work_op(kCmdOpDlssEvaluate, true, classify_consumer(kCmdOpDlssEvaluate));
    if (__builtin_expect(census::enabled(), 0)) { // gate 67: DLSS's inputs read, its output written (flag 16)
        for (const Image* img : {desc.color, desc.depth, desc.motion_vectors, desc.exposure, desc.reactive})
            if (img)
                census_copy(nullptr, img, 0, 0, 0);
        if (desc.output)
            census_copy(desc.output, nullptr, 0, 0, 0);
        if (census::Granule* g = census_granule())
            g->flags |= 16u;
    }
    emit_dlss_evaluate(desc);
    unbarriered_cs_unknown_ = true;
    if (__builtin_expect(nvperf_ranges_, 0))
        nvperf_note_label_cold("DLSS_Evaluate");
    trace_submit_work(kCmdOpDlssEvaluate);
    finish_work_op(kCmdOpDlssEvaluate, this_op);
}

void Translator::cmd_dlss_rr_capture(const DlssRrCaptureDesc& desc) {
    flush_cs_run_if_active();
    has_rt_or_dlss_ops_ = true;
    pgo_enabled_this_close_ = false;
    const uint32_t this_op = prepare_work_op(kCmdOpDlssRrCapture, true, classify_consumer(kCmdOpDlssRrCapture));
    if (__builtin_expect(census::enabled(), 0)) { // gate 67: the RR capture reads its guides (flag 16)
        for (const Image* img : {desc.gbuf0_albedo, desc.gbuf1_normal_rough, desc.gbuf2_specular, desc.depth,
                                 desc.specular_hit_dist, desc.source})
            if (img)
                census_copy(nullptr, img, 0, 0, 0);
        if (census::Granule* g = census_granule())
            g->flags |= 16u;
    }
    emit_dlss_rr_capture(desc);
    unbarriered_cs_unknown_ = true;
    if (__builtin_expect(nvperf_ranges_, 0))
        nvperf_note_label_cold("DLSS_RR_Capture");
    if (cb_open_)
        crumb(kCmdOpDlssRrCapture);
    finish_work_op(kCmdOpDlssRrCapture, this_op);
}

void Translator::cmd_rt_local_shadow_unpack(Image* src_6bit, Image* dst_8bit, Image* prim_tilemap, Image* sec_tilemap,
                                            Image* sec_atlas) {
    flush_cs_run_if_active();
    pgo_enabled_this_close_ = false;
    const uint32_t this_op =
        prepare_work_op(kCmdOpRtLocalShadowUnpack, true, classify_consumer(kCmdOpRtLocalShadowUnpack));
    emit_rt_local_shadow_unpack(src_6bit, dst_8bit, prim_tilemap, sec_tilemap, sec_atlas);
    unbarriered_cs_unknown_ = true;
    if (__builtin_expect(nvperf_ranges_, 0))
        nvperf_note_label_cold("RT_LocalShadow_Unpack");
    if (cb_open_)
        crumb(kCmdOpRtLocalShadowUnpack);
    finish_work_op(kCmdOpRtLocalShadowUnpack, this_op);
}

void Translator::emit_dlss_rr_capture(const DlssRrCaptureDesc& op) {
    flush_pending_clears();
    end_rendering();

    if (op.kind == DlssRrCaptureDesc::Kind::NrEvaluate) {
        if (!op.source || op.source->samples != 1)
            return;
        if (split_before_next_work_ || heaps_bound_ || compute_family_)
            split_segment(true);
        if (unbarriered_prods_ != 0 || work_since_barrier_ || copy_ran_since_barrier_) {
            ensure_cb_open();
            if (__builtin_expect(conservative_barriers_, 0)) {
                emit_full_dep();
            } else {
                VkPipelineStageFlags2 ss = 0;
                VkAccessFlags2 sa = 0;
                seg_entry_src(compute_family_, supports_native_rt_, ctx_.supports_native_rt_maintenance1(), ss, sa);
                constexpr VkPipelineStageFlags2 ds = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
                                                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                                     VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                constexpr VkAccessFlags2 da = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_UNIFORM_READ_BIT |
                                              VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT |
                                              VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                                              VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
                emit_dep(ss, sa, ds, da);
            }
            ++stats_.barriers_emitted;
        }
        use_image(op.source);
        (void)note_intralist_pool_handoff(op.source);
        const bool is_srgb_fmt =
            (op.source->format == VK_FORMAT_R8G8B8A8_SRGB || op.source->format == VK_FORMAT_B8G8R8A8_SRGB);
        const bool needs_view = op.hdr.enabled || is_srgb_fmt;
        VkImageView src_view = VK_NULL_HANDLE;
        if (needs_view) {
            ViewKey vk{};
            vk.type = VK_IMAGE_VIEW_TYPE_2D;
            vk.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
            vk.format = op.source->format;
            vk.base_mip = 0;
            vk.mip_count = 1;
            vk.base_layer = 0;
            vk.layer_count = 1;
            std::string why;
            ImageView* iv = ctx_.get_view(op.source, vk, why);
            if (!iv) {
                char quoted[512];
                DIAG(gpu_dlss_failed, "type=nr_src_view text=%s", diag::quote(quoted, sizeof quoted, why.c_str()));
                return;
            }
            src_view = ctx_.ensure_image_view(iv);
            if (!src_view)
                return;
        }
        Recording::DlssNrEvalOp nr_op{};
        if (!ctx_.dlss_nr_prepare_evaluate(op.source, op.hdr.enabled ? &op.hdr : nullptr, src_view, nr_op))
            return;
        alias_event(op.source, Recording::AliasEvent::Read, "DlssNr src");
        alias_event(op.source, Recording::AliasEvent::Write, "DlssNr dst");
        rec_->segments[seg_idx_].dlss_nr_evals.push_back(std::move(nr_op));
        if (__builtin_expect(ctx_.dlss_fg_active(), 0))
            note_dlss_written_img(op.source);

        forget_bound_state();
        heaps_bound_ = false;
        bind_flags_ |= kBindHeapsChanged | kBindDispatchDirty;
        split_before_next_work_ = true;
        stored_count_ = 0;
        stored_overflow_ = false;
        stored_had_transfer_clear_ = false;
        copy_ran_since_barrier_ = false;
        forget_copies();
        dependency_is_full();
        seg_entry_owed_ = 0;
        seg_entry_emitted_ = true;
        ++stats_.dispatches;
        note_seg_image_use();
        return;
    }

    if (op.kind == DlssRrCaptureDesc::Kind::FgHudless || op.kind == DlssRrCaptureDesc::Kind::RrPreTransparency) {
        if (!op.source || op.source->samples != 1)
            return;
        const bool is_hudless = (op.kind == DlssRrCaptureDesc::Kind::FgHudless);
        const bool is_hdr_hudless = is_hudless && op.hdr.enabled;
        if (split_before_next_work_ || compute_family_ || (is_hdr_hudless && heaps_bound_))
            split_segment(true);
        ensure_cb_open();
        if (unbarriered_prods_ != 0 || work_since_barrier_ || copy_ran_since_barrier_) {
            if (__builtin_expect(conservative_barriers_, 0)) {
                emit_full_dep();
            } else {
                VkPipelineStageFlags2 ss = 0;
                VkAccessFlags2 sa = 0;
                seg_entry_src(compute_family_, supports_native_rt_, ctx_.supports_native_rt_maintenance1(), ss, sa);
                const VkPipelineStageFlags2 ds =
                    is_hdr_hudless ? (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT)
                                   : VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                const VkAccessFlags2 da = is_hdr_hudless
                                              ? (VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                                                 VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT)
                                              : (VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
                emit_dep(ss, sa, ds, da);
            }
            ++stats_.barriers_emitted;
        }
        const bool written_in_list = is_hudless && (std::find(dlss_written_imgs_.begin(), dlss_written_imgs_.end(),
                                                              op.source) != dlss_written_imgs_.end());
        use_image(op.source);
        VkImageView hdr_src_view = VK_NULL_HANDLE;
        if (is_hdr_hudless) {
            ViewKey vk{};
            vk.type = VK_IMAGE_VIEW_TYPE_2D;
            vk.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
            vk.format = op.source->format;
            vk.base_mip = 0;
            vk.mip_count = 1;
            vk.base_layer = 0;
            vk.layer_count = 1;
            std::string why;
            ImageView* iv = ctx_.get_view(op.source, vk, why);
            if (!iv) {
                char quoted[512];
                DIAG(gpu_dlss_failed, "type=hudless_hdr_view text=%s", diag::quote(quoted, sizeof quoted, why.c_str()));
                return;
            }
            hdr_src_view = ctx_.ensure_image_view(iv);
            if (!hdr_src_view)
                return;
        }
        alias_event(op.source, Recording::AliasEvent::Read, is_hudless ? "DlssFgHudless src" : "DlssRrPreTransp src");
        D3D12Rect hudless_src_rect{};
        std::shared_ptr<Recording::FgImage> hudless_target;
        Recording::DlssRrPreTranspCommit pre_transp_commit{};
        const bool ok =
            is_hudless
                ? (__builtin_expect(ctx_.has_dlss_fg_hudless_hook_for_test(), 0)
                       ? ctx_.run_dlss_fg_hudless_hook_for_test(cmd_, op.source, is_hdr_hudless ? &op.hdr : nullptr,
                                                                hdr_src_view, &hudless_src_rect, &hudless_target)
                       : ctx_.dlss_fg_record_hudless_capture(cmd_, op.source, is_hdr_hudless ? &op.hdr : nullptr,
                                                             hdr_src_view, &hudless_src_rect, &hudless_target))
                : ctx_.dlss_rr_record_pre_transp_capture(cmd_, op.source, &pre_transp_commit);
        if (ok) {
            if (is_hudless) {
                rec_->segments[seg_idx_].has_dlss_hudless = true;
                rec_->dlss_hudless_captures.push_back(
                    {op.source, std::move(hudless_target), hudless_src_rect, written_in_list, is_hdr_hudless});
                if (is_hdr_hudless) {
                    // HDR HUD-less capture records a classic VkDescriptorSet compute dispatch; isolate it from
                    // subsequent VK_EXT_descriptor_heap guest work and force pipeline/descriptor rebinding.
                    forget_bound_state();
                    heaps_bound_ = false;
                    bind_flags_ |= kBindHeapsChanged | kBindDispatchDirty;
                    split_before_next_work_ = true;
                    stored_count_ = 0;
                    stored_overflow_ = false;
                    stored_had_transfer_clear_ = false;
                    copy_ran_since_barrier_ = false;
                    forget_copies();
                    dependency_is_full();
                    seg_entry_owed_ = 0;
                    seg_entry_emitted_ = true;
                    ++stats_.dispatches;
                } else {
                    copy_ran_since_barrier_ = true;
                    unbarriered_prods_ |= kProdTransfer;
                }
            } else {
                rec_->segments[seg_idx_].dlss_rr_pre_transp_commits.push_back(pre_transp_commit);
                copy_ran_since_barrier_ = true;
                unbarriered_prods_ |= kProdTransfer;
            }
            note_seg_image_use();
        }
        return;
    }

    if (heaps_bound_ || compute_family_)
        split_segment(true);
    if (!op.gbuf0_albedo || !op.gbuf1_normal_rough || !op.gbuf2_specular || !op.depth)
        return;
    ensure_cb_open();

    if (unbarriered_prods_ != 0 || work_since_barrier_ || copy_ran_since_barrier_) {
        if (__builtin_expect(conservative_barriers_, 0)) {
            emit_full_dep();
        } else {
            VkPipelineStageFlags2 ss = 0;
            VkAccessFlags2 sa = 0;
            seg_entry_src(compute_family_, supports_native_rt_, ctx_.supports_native_rt_maintenance1(), ss, sa);
            constexpr VkPipelineStageFlags2 ds =
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
            constexpr VkAccessFlags2 da = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                                          VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
            emit_dep(ss, sa, ds, da);
        }
        ++stats_.barriers_emitted;
    }

    auto make_sampled_view = [&](Image* img, const char* label) -> VkImageView {
        if (!img || img->samples != 1)
            return VK_NULL_HANDLE;
        use_image(img);
        (void)note_intralist_pool_handoff(img);
        const bool is_depth_img = (img->aspects & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
        ViewKey vk{};
        vk.type = VK_IMAGE_VIEW_TYPE_2D;
        vk.aspect = is_depth_img ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
        vk.format = img->format;
        vk.base_mip = 0;
        vk.mip_count = 1;
        vk.base_layer = 0;
        vk.layer_count = 1;
        std::string why;
        ImageView* iv = ctx_.get_view(img, vk, why);
        if (!iv) {
            char quoted[512];
            DIAG(gpu_dlss_failed, "type=rr_view_create target=%s text=%s", label,
                 diag::quote(quoted, sizeof quoted, why.c_str()));
            return VK_NULL_HANDLE;
        }
        return ctx_.ensure_image_view(iv);
    };

    const VkImageView g0_view = make_sampled_view(op.gbuf0_albedo, "gbuf0_albedo");
    const VkImageView g1_view = make_sampled_view(op.gbuf1_normal_rough, "gbuf1_normal_rough");
    const VkImageView g2_view = make_sampled_view(op.gbuf2_specular, "gbuf2_specular");
    const VkImageView depth_view = make_sampled_view(op.depth, "depth");
    if (!g0_view || !g1_view || !g2_view || !depth_view)
        return;

    alias_event(op.gbuf0_albedo, Recording::AliasEvent::Read, "DlssRrCapture gbuf0");
    alias_event(op.gbuf1_normal_rough, Recording::AliasEvent::Read, "DlssRrCapture gbuf1");
    alias_event(op.gbuf2_specular, Recording::AliasEvent::Read, "DlssRrCapture gbuf2");
    alias_event(op.depth, Recording::AliasEvent::Read, "DlssRrCapture depth");

    VkImageView hit_view = VK_NULL_HANDLE;
    uint32_t hit_w = 0;
    uint32_t hit_h = 0;
    if (op.specular_hit_dist && op.specular_hit_dist->samples == 1 &&
        (op.specular_hit_dist->aspects & VK_IMAGE_ASPECT_COLOR_BIT) != 0 &&
        (op.specular_hit_dist->usage & VK_IMAGE_USAGE_SAMPLED_BIT) != 0) {
        hit_view = make_sampled_view(op.specular_hit_dist, "specular_hit_dist");
        if (hit_view != VK_NULL_HANDLE) {
            alias_event(op.specular_hit_dist, Recording::AliasEvent::Read, "DlssRrCapture spec_hit");
            hit_w = op.specular_hit_dist->width;
            hit_h = op.specular_hit_dist->height;
        }
    }

    const bool g0_sw_srgb_decode =
        (op.gbuf0_albedo->format != VK_FORMAT_R8G8B8A8_SRGB && op.gbuf0_albedo->format != VK_FORMAT_B8G8R8A8_SRGB &&
         op.gbuf0_albedo->dxgi_format == 29u);

    Recording::DlssRrCommit rr_commit{};
    if (ctx_.dlss_rr_record_capture(cmd_, op, g0_view, g0_sw_srgb_decode, g1_view, g2_view, depth_view, hit_view, hit_w,
                                    hit_h, &rr_commit)) {
        rec_->segments[seg_idx_].dlss_rr_commits.push_back(rr_commit);
        forget_bound_state();
        heaps_bound_ = false;
        bind_flags_ |= kBindHeapsChanged | kBindDispatchDirty;
        split_before_next_work_ = true;
        stored_count_ = 0;
        stored_overflow_ = false;
        stored_had_transfer_clear_ = false;
        copy_ran_since_barrier_ = false;
        forget_copies();
        dependency_is_full();
        seg_entry_owed_ = 0;
        seg_entry_emitted_ = true;
        ++stats_.dispatches;
        note_seg_image_use();
    }
}

void Translator::emit_rt_local_shadow_unpack(Image* src_6bit, Image* dst_8bit, Image* prim_tilemap, Image* sec_tilemap,
                                             Image* sec_atlas) {
    flush_pending_clears();
    end_rendering();

    if (!src_6bit || !dst_8bit || src_6bit == dst_8bit || src_6bit->samples != 1 || dst_8bit->samples != 1 ||
        src_6bit->format != VK_FORMAT_R8_UINT || dst_8bit->format != VK_FORMAT_R8_UINT || src_6bit->width == 0 ||
        src_6bit->height == 0 || dst_8bit->width < src_6bit->width || dst_8bit->height < src_6bit->height) {
        return;
    }
    if (heaps_bound_ || compute_family_)
        split_segment(true);
    ensure_cb_open();
    if (unbarriered_prods_ != 0 || work_since_barrier_ || copy_ran_since_barrier_) {
        if (__builtin_expect(conservative_barriers_, 0)) {
            emit_full_dep();
        } else {
            VkPipelineStageFlags2 ss = 0;
            VkAccessFlags2 sa = 0;
            seg_entry_src(compute_family_, supports_native_rt_, ctx_.supports_native_rt_maintenance1(), ss, sa);
            emit_dep(ss, sa, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                     VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
        }
        ++stats_.barriers_emitted;
    }

    auto make_view = [&](Image* img, VkFormat fmt, const char* label) -> VkImageView {
        use_image(img);
        (void)note_intralist_pool_handoff(img);
        ViewKey vk{};
        vk.type = VK_IMAGE_VIEW_TYPE_2D;
        vk.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        vk.format = fmt;
        vk.base_mip = 0;
        vk.mip_count = 1;
        vk.base_layer = 0;
        vk.layer_count = 1;
        std::string why;
        ImageView* iv = ctx_.get_view(img, vk, why);
        if (!iv) {
            char quoted[512];
            DIAG(gpu_rt_local_shadow_unpack_failed, "reason=view_create target=%s text=%s", label,
                 diag::quote(quoted, sizeof quoted, why.c_str()));
            return VK_NULL_HANDLE;
        }
        return ctx_.ensure_image_view(iv);
    };

    const VkImageView src_view = make_view(src_6bit, VK_FORMAT_R8_UINT, "src");
    const VkImageView dst_view = make_view(dst_8bit, VK_FORMAT_R8_UINT, "dst");
    if (!src_view || !dst_view)
        return;

    VkImageView prim_tm_view = VK_NULL_HANDLE;
    VkImageView sec_tm_view = VK_NULL_HANDLE;
    VkImageView sec_at_view = VK_NULL_HANDLE;
    const bool use_composite =
        prim_tilemap && sec_tilemap && sec_atlas && prim_tilemap != sec_tilemap &&
        prim_tilemap->format == VK_FORMAT_R32_UINT && sec_tilemap->format == VK_FORMAT_R32_UINT &&
        sec_atlas->format == VK_FORMAT_R8_UINT && prim_tilemap->samples == 1 && sec_tilemap->samples == 1 &&
        sec_atlas->samples == 1 && prim_tilemap->width > 0 && prim_tilemap->height > 0 &&
        sec_tilemap->width >= prim_tilemap->width && sec_tilemap->height >= prim_tilemap->height &&
        sec_atlas->width >= src_6bit->width && sec_atlas->height >= src_6bit->height;
    if (use_composite) {
        prim_tm_view = make_view(prim_tilemap, VK_FORMAT_R32_UINT, "prim_tilemap");
        sec_tm_view = make_view(sec_tilemap, VK_FORMAT_R32_UINT, "sec_tilemap");
        sec_at_view = make_view(sec_atlas, VK_FORMAT_R8_UINT, "sec_atlas");
        if (!prim_tm_view || !sec_tm_view || !sec_at_view) {
            prim_tilemap = nullptr;
            sec_tilemap = nullptr;
            sec_atlas = nullptr;
            prim_tm_view = VK_NULL_HANDLE;
            sec_tm_view = VK_NULL_HANDLE;
            sec_at_view = VK_NULL_HANDLE;
        }
    } else {
        prim_tilemap = nullptr;
        sec_tilemap = nullptr;
        sec_atlas = nullptr;
    }

    alias_event(src_6bit, Recording::AliasEvent::Read, "RtLocalShadowUnpack src");
    alias_event(dst_8bit, Recording::AliasEvent::Write, "RtLocalShadowUnpack dst");
    if (prim_tilemap) {
        alias_event(prim_tilemap, Recording::AliasEvent::Read, "RtLocalShadowUnpack prim_tilemap");
        alias_event(sec_tilemap, Recording::AliasEvent::Read, "RtLocalShadowUnpack sec_tilemap");
        alias_event(sec_tilemap, Recording::AliasEvent::Write, "RtLocalShadowUnpack sec_tilemap");
        alias_event(sec_atlas, Recording::AliasEvent::Read, "RtLocalShadowUnpack sec_atlas");
    }

    if (ctx_.record_rt_local_shadow_unpack(cmd_, src_6bit, src_view, dst_8bit, dst_view, prim_tilemap, prim_tm_view,
                                           sec_tilemap, sec_tm_view, sec_atlas, sec_at_view)) {
        forget_bound_state();
        heaps_bound_ = false;
        bind_flags_ |= kBindHeapsChanged | kBindDispatchDirty;
        split_before_next_work_ = true;
        stored_count_ = 0;
        stored_overflow_ = false;
        stored_had_transfer_clear_ = false;
        copy_ran_since_barrier_ = false;
        forget_copies();
        dependency_is_full();
        seg_entry_owed_ = 0;
        seg_entry_emitted_ = true;
        ++stats_.dispatches;
        note_seg_image_use();
    }
}

void Translator::emit_dlss_evaluate(const DlssEvaluateDesc& op) {
    flush_pending_clears();
    end_rendering();
    if (heaps_bound_ || compute_family_)
        split_segment(true);
    if (!op.color || !op.depth || !op.motion_vectors || !op.output)
        stop_close("DlssEvaluate missing required image (color/depth/mv/output)");

    if (unbarriered_prods_ != 0 || work_since_barrier_ || copy_ran_since_barrier_) {
        ensure_cb_open();
        if (__builtin_expect(conservative_barriers_, 0)) {
            emit_full_dep();
        } else {
            VkPipelineStageFlags2 ss = 0;
            VkAccessFlags2 sa = 0;
            seg_entry_src(compute_family_, supports_native_rt_, ctx_.supports_native_rt_maintenance1(), ss, sa);
            constexpr VkPipelineStageFlags2 ds = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
                                                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                                 VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
            constexpr VkAccessFlags2 da =
                VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            emit_dep(ss, sa, ds, da);
        }
        ++stats_.barriers_emitted;
    }

    auto make_res = [&](Image* img, bool read_write, const char* label) -> DlssImageResource {
        use_image(img, /*volatile_uav_ref=*/false, /*is_write=*/read_write);
        if (read_write) {
            trigger_intralist_pool_handoff(img, kDomCompute);
            clear_discarded_attachment(img);
        } else {
            (void)note_intralist_pool_handoff(img);
        }
        if (img->samples != 1)
            stop_close("DlssEvaluate %s image has %llu samples (must be 1)", 0, img->samples);
        const bool is_depth_img = (img->aspects & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
        if (read_write && (img->usage & VK_IMAGE_USAGE_STORAGE_BIT) == 0) {
            char msg[256];
            std::snprintf(msg, sizeof msg, "DlssEvaluate %s image lacks VK_IMAGE_USAGE_STORAGE_BIT (fmt=%d usage=0x%x)",
                          label, int(img->format), img->usage);
            stop_loudly(msg, 0);
        }
        ViewKey vk{};
        vk.type = VK_IMAGE_VIEW_TYPE_2D;
        vk.aspect = is_depth_img ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
        vk.format = img->format;
        if (read_write) {
            if (vk.format == VK_FORMAT_R8G8B8A8_SRGB)
                vk.format = VK_FORMAT_R8G8B8A8_UNORM;
            else if (vk.format == VK_FORMAT_B8G8R8A8_SRGB)
                vk.format = VK_FORMAT_B8G8R8A8_UNORM;
        }
        vk.base_mip = 0;
        vk.mip_count = 1;
        vk.base_layer = 0;
        vk.layer_count = 1;
        std::string why;
        ImageView* iv = ctx_.get_view(img, vk, why);
        if (!iv) {
            char msg[320];
            std::snprintf(msg, sizeof msg, "DlssEvaluate %s view failed: %s", label, why.c_str());
            stop_loudly(msg, 0);
        }
        DlssImageResource r{};
        r.image = img->image;
        r.view = ctx_.ensure_image_view(iv);
        r.subresource_range = {vk.aspect, 0, 1, 0, 1};
        r.barrier_aspect_mask = img->aspects;
        r.format = vk.format;
        r.width = img->width;
        r.height = img->height;
        r.read_write = read_write;
        r.current_layout = VK_IMAGE_LAYOUT_GENERAL;
        r.restore_layout = VK_IMAGE_LAYOUT_GENERAL;
        return r;
    };

    alias_event(op.color, Recording::AliasEvent::Read, "DlssEvaluate color");
    alias_event(op.depth, Recording::AliasEvent::Read, "DlssEvaluate depth");
    alias_event(op.motion_vectors, Recording::AliasEvent::Read, "DlssEvaluate motion_vectors");
    alias_event(op.output, Recording::AliasEvent::Init, "DlssEvaluate output");

    DlssSrEvalParams eval{};
    eval.color = make_res(op.color, false, "color");
    eval.depth = make_res(op.depth, false, "depth");
    eval.motion_vectors = make_res(op.motion_vectors, false, "motion_vectors");
    eval.output = make_res(op.output, true, "output");
    if (op.exposure && !op.auto_exposure && op.exposure->samples == 1 &&
        (op.exposure->aspects & VK_IMAGE_ASPECT_COLOR_BIT) != 0 &&
        (op.exposure->usage & VK_IMAGE_USAGE_SAMPLED_BIT) != 0) {
        alias_event(op.exposure, Recording::AliasEvent::Read, "DlssEvaluate exposure");
        eval.exposure = make_res(op.exposure, false, "exposure");
    }
    if (op.reactive && op.reactive->samples == 1 && (op.reactive->aspects & VK_IMAGE_ASPECT_COLOR_BIT) != 0 &&
        (op.reactive->usage & VK_IMAGE_USAGE_SAMPLED_BIT) != 0) {
        alias_event(op.reactive, Recording::AliasEvent::Read, "DlssEvaluate reactive");
        eval.bias_current_color_mask = make_res(op.reactive, false, "reactive");
    }
    eval.render_subrect_width = op.render_width ? op.render_width : op.color->width;
    eval.render_subrect_height = op.render_height ? op.render_height : op.color->height;
    eval.jitter_offset_x = op.jitter_x;
    eval.jitter_offset_y = op.jitter_y;
    eval.mv_scale_x = op.mv_scale_x;
    eval.mv_scale_y = op.mv_scale_y;
    eval.pre_exposure = op.pre_exposure > 0.0f ? op.pre_exposure : 1.0f;
    eval.exposure_scale = 1.0f;
    eval.sharpness = op.enable_sharpening ? op.sharpness : 0.0f;
    eval.frame_time_delta_ms = op.frame_time_delta_ms;
    eval.reset = op.reset;
    eval.manage_barriers = true;

    Recording::DlssEvalOp eval_op{};
    if (!ctx_.dlss_sr_prepare_evaluate(op, eval, rec_, eval_op))
        stop_loudly("DlssEvaluate: NGX SR/RR feature preparation failed (see stderr)", 0);
    if (rec_->breadcrumb_slot != UINT32_MAX)
        eval_op.diag_op_idx = diag_op_idx_ - 1;
    if (crumb_zero_in_cb_)
        seg_cb_content_ |= Recording::kSegCbMarker;
    rec_->segments[seg_idx_].dlss_evals.push_back(eval_op);
    if (__builtin_expect(ctx_.dlss_fg_active(), 0))
        note_dlss_written_img(op.output);

    forget_bound_state();
    heaps_bound_ = false;
    bind_flags_ |= kBindHeapsChanged | kBindDispatchDirty;
    split_before_next_work_ = true;
    stored_count_ = 0;
    stored_overflow_ = false;
    stored_had_transfer_clear_ = false;
    copy_ran_since_barrier_ = false;
    forget_copies();
    dependency_is_full();
    seg_entry_owed_ = 0;
    seg_entry_emitted_ = true;
    ++stats_.dispatches;
    note_seg_image_use();
}

} // namespace xlat_detail

using namespace xlat_detail;

// ============================================================================
// DirectRecorder RT & DLSS wrappers
// ============================================================================

void DirectRecorder::cmd_rt_op(RtOpPayload payload) {
    impl_->cmd_rt_op(std::move(payload));
}
void DirectRecorder::cmd_dlss_evaluate(const DlssEvaluateDesc& desc) {
    impl_->cmd_dlss_evaluate(desc);
}
void DirectRecorder::cmd_dlss_rr_capture(const DlssRrCaptureDesc& desc) {
    impl_->cmd_dlss_rr_capture(desc);
}
void DirectRecorder::cmd_rt_local_shadow_unpack(Image* src_6bit, Image* dst_8bit, Image* prim_tilemap,
                                                Image* sec_tilemap, Image* sec_atlas) {
    impl_->cmd_rt_local_shadow_unpack(src_6bit, dst_8bit, prim_tilemap, sec_tilemap, sec_atlas);
}

} // namespace host::gfx
