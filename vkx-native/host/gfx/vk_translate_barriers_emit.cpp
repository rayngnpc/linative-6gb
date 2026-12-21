#include "gfx/vk_translate_internal.h"

// Vulkan sync2 stage/access lowering, narrowed barrier flushing, owed-domain settlement, and dependency emission.

namespace host::gfx::xlat_detail {

void sanitize_for_queue(VkPipelineStageFlags2& stage, VkAccessFlags2& access, bool compute_family) noexcept {
    if (compute_family) {
        stage &= ~kGfxOnlyStages;
        access &= ~kGfxOnlyAccess;
        if (stage == 0) {
            stage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
            access &= VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                      VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
        }
    }
    if (stage == 0) {
        stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        access = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    }
}

void producers_to_src(uint8_t prods, bool compute_family, VkPipelineStageFlags2& out_stage,
                      VkAccessFlags2& out_access) noexcept {
    out_stage = 0;
    out_access = 0;
    if (prods & kProdCompute) {
        out_stage |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        out_access |= VK_ACCESS_2_SHADER_WRITE_BIT;
    }
    if (!compute_family) {
        if (prods & kProdGfxShader) {
            out_stage |= VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
            out_access |= VK_ACCESS_2_SHADER_WRITE_BIT;
        }
        if (prods & kProdColorAtt) {
            out_stage |= VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            out_access |= VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        }
        if (prods & kProdDepthAtt) {
            out_stage |= VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
            out_access |= VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        }
    }
    if (prods & kProdTransfer) {
        out_stage |= VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        out_access |= VK_ACCESS_2_TRANSFER_WRITE_BIT;
    }
    if (prods & kProdIndirectRead)
        out_stage |= VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
    sanitize_for_queue(out_stage, out_access, compute_family);
}

// Conservative cross-segment/cross-list producer stages and write accesses without ALL_COMMANDS or MEMORY_READ
// (covering RAW/WAW writes from prior lists/fixups/RT builds and WAR execution dependencies for all prior reads).
void seg_entry_src(bool compute_family, bool native_rt, bool native_rt_maint1, VkPipelineStageFlags2& out_stage,
                   VkAccessFlags2& out_access) noexcept {
    if (compute_family) {
        out_stage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT |
                    VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
        out_access = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    } else {
        out_stage = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
        out_access = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    }
    if (native_rt) {
        out_stage |= VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        if (native_rt_maint1)
            out_stage |= VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR;
        out_access |= VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    }
}

void consumer_to_dst(const ConsumerInfo& ci, bool compute_family, bool native_rt, VkPipelineStageFlags2& out_stage,
                     VkAccessFlags2& out_access) noexcept {
    out_stage = 0;
    out_access = 0;
    const VkAccessFlags2 rt_read = native_rt ? VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR : 0ull;
    if (ci.domains & kDomCompute) {
        out_stage |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        out_access |=
            VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | rt_read;
    }
    if (ci.domains & kDomIndirect) {
        out_stage |= VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
        out_access |= VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
    }
    if (ci.domains & kDomTransfer) {
        out_stage |= VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        out_access |= VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    }
    if (ci.domains & kDomClear) {
        out_stage |= VK_PIPELINE_STAGE_2_CLEAR_BIT;
        out_access |= VK_ACCESS_2_TRANSFER_WRITE_BIT;
    }
    if (!compute_family) {
        if (ci.domains & kDomGfxShader) {
            // ALL_GRAPHICS would stall DRAW_INDIRECT even after the argument and count ranges proved disjoint.
            // Input fetches and attachment accesses have their own consumer domains.
            out_stage |= kGraphicsShaderStages;
            out_access |=
                VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | rt_read;
        }
        if (ci.domains & kDomVertexInput) {
            out_stage |= VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT;
            out_access |= VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT;
        }
        if (ci.domains & kDomAttachment) {
            out_stage |= VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                         VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
            out_access |= VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                          VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                          VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        }
    }
    sanitize_for_queue(out_stage, out_access, compute_family);
}
// Per-recording translation state: everything is reset at the start of each Close so a reused list never inherits
// bindings.

void Translator::retire_covered_aux_state(VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                                          VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) noexcept {
    constexpr VkPipelineStageFlags2 kDepthStages =
        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    constexpr VkPipelineStageFlags2 kAttStages = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | kDepthStages;
    constexpr VkAccessFlags2 kAttWrites =
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    constexpr VkAccessFlags2 kAttRW = kAttWrites | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                                      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    const bool src_all = (src_stage & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) != 0;
    const bool dst_all = (dst_stage & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) != 0;
    const bool src_att =
        (!stored_had_color_ ||
         ((src_all || (src_stage & VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT) != 0) &&
          (src_access & (VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT)) != 0)) &&
        (!stored_had_depth_ ||
         ((src_all || (src_stage & kDepthStages) == kDepthStages) &&
          (src_access & (VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)) != 0)) &&
        (!stored_had_transfer_clear_ ||
         ((src_all || (src_stage & (VK_PIPELINE_STAGE_2_CLEAR_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT)) != 0) &&
          (src_access & (VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT)) != 0));
    const bool dst_att =
        (dst_all || ((dst_stage & kAttStages) == kAttStages &&
                     (dst_stage & (VK_PIPELINE_STAGE_2_CLEAR_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT)))) &&
        ((dst_access & (VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT)) ==
             (VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT) ||
         (dst_access & kAttRW) == kAttRW);
    if (src_att && dst_att) {
        stored_count_ = 0;
        stored_overflow_ = false;
        stored_had_color_ = false;
        stored_had_depth_ = false;
        stored_had_transfer_clear_ = false;
    }
    const bool src_xfer =
        (src_all || (src_stage & VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT) == VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT) &&
        (src_access & (VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT)) != 0;
    const bool dst_xfer =
        (dst_all || (dst_stage & VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT) == VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT) &&
        ((dst_access & (VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT)) ==
             (VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT) ||
         (dst_access & (VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT)) ==
             (VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT));
    if (src_xfer && dst_xfer) {
        copy_ran_since_barrier_ = false;
        forget_copies();
        marker_written_ = false;
        written_marker_count_ = 0;
        written_marker_overflow_ = false;
    }
}

void Translator::flush_barrier(const ConsumerInfo& ci) {
    if (pb_.pending)
        flush_ms_run_if_active();
    if ((uav_barrier_elision_ || tight_indirect_barriers_) && ci.is_segment_end && !capturing_) {
        if (deferred_cs_pending_) {
            census_.uav_barriers_close_elided += deferred_cs_absorbed_;
            census_.uav_barriers_elided += deferred_cs_absorbed_;
            clear_deferred_cs();
        }
        if (pb_.pending) {
            ++census_.uav_barriers_total;
            if (!pb_.force_full && !pb_.has_enhanced_global) {
                // Soundness invariant (Close-barrier elision): guest command lists routinely end with no trailing
                // barrier at all, so every cross-list / cross-segment consumer already synchronizes itself — the next
                // guest segment begins with seg_entry_owed_ = kDomAll, fixup/detile/PresentX emit their own
                // pre-barriers, CPU-reads tail flushes host visibility, and cross-queue/CPU waits order via semaphores.
                // Segments with `rt_ops` are equally safe: `prepare_work_op(RtOp)` already settled prior `seg->cmd`
                // work before `rt_ops` was populated, no non-RtOp command can follow in `seg->cmd`
                // (`split_before_next_work_ = true`), and `rt_cb` executes after `seg->cmd` while `seg+1` begins with
                // `seg_entry_src()` covering `AS_BUILD | AS_COPY`.
                // Segments with `dlss_evals` / `dlss_nr_evals` are equally safe: `cmd_dlss_evaluate` / `NrEvaluate`
                // already settled prior `seg->cmd` work before DLSS and set `split_before_next_work_ = true` (so no
                // non-DLSS work can follow in `seg->cmd`), `dlss_cb` executes AFTER `seg->cmd` with its own pre/post
                // barriers (`manage_barriers = true` / explicit blit barriers), and `seg+1` / PresentX begins with
                // `seg_entry_owed_ = kDomAll`. Emitting a trailing Close barrier into `seg->cmd` ran BEFORE `dlss_cb`
                // and duplicated the pre-DLSS barrier. Any pending `UNDEFINED -> GENERAL` alias-handoff layout
                // transitions are emitted directly via `flush_pending_handoffs_only()` without an `ALL_COMMANDS`
                // memory flush.
                const bool had_alias_handoff = pb_.has_alias_handoff;
                const bool had_pending_handoffs = !pending_handoff_images_.empty();
                if (had_pending_handoffs) {
                    flush_crumb();
                    flush_pending_handoffs_only(ci);
                    if (had_alias_handoff)
                        ++census_.alias_handoff_narrow;
                }
                pb_.reset();
                if (__builtin_expect(uav_barrier_elision_, 1))
                    reset_pb_uav_meta();
                if (!had_pending_handoffs) {
                    ++census_.uav_barriers_close_elided;
                    ++census_.uav_barriers_elided;
                    ++tel_coalesced_;
                }
                return;
            }
        } else if (!pending_handoff_images_.empty()) {
            flush_crumb();
            flush_pending_handoffs_only(ci);
            return;
        }
    } else if (ci.is_segment_end && deferred_cs_pending_) {
        promote_deferred_cs_into_pending();
    }
    if ((!pb_.pending && pending_handoff_images_.empty()) ||
        (ci.defer_barrier && !conservative_barriers_ && pending_handoff_images_.empty()))
        return;
    const PendingBarrier pb = pb_;
    pb_.reset();
    if (__builtin_expect(uav_barrier_elision_, 1))
        reset_pb_uav_meta();
    flush_crumb(); // a barrier ends a run of draws or dispatches
    if (!conservative_barriers_ && all_synced_no_work()) {
        // A prior full barrier (e.g. SyncTopOfPipeX / begin_segment_work / LegacyAliasing) already synchronized all
        // preceding work to every consumer domain with zero intervening GPU work: elide the duplicate memory barrier,
        // but NEVER drop pending UNDEFINED -> GENERAL alias hand-off layout transitions.
        if (!pending_handoff_images_.empty()) {
            flush_pending_handoffs_only(ci);
            return;
        }
        ++tel_coalesced_;
        return;
    }
    if (conservative_barriers_ || pb.force_full || ci.force_full || ci.is_segment_end || ci.domains == 0) {
        const FullBarrierCause cause = pb.force_full       ? FullBarrierCause::AliasDiscard
                                       : ci.is_segment_end ? FullBarrierCause::Close
                                                           : FullBarrierCause::Global;
        full_dependency_now(cause);
        return;
    }
    uint8_t owed_for_ci = 0;
    for (uint32_t d = 0; d < kNumDoms; ++d)
        if (ci.domains & (1u << d))
            owed_for_ci |= owed_prods_[d];
    if (ci.domains & kDomIndirect)
        owed_for_ci |= deferred_indirect_prods_;
    const uint8_t src_prods = unbarriered_prods_ | owed_for_ci;
    const bool need_seg_entry = (seg_entry_owed_ & ci.domains) != 0;
    const bool barrier_wants_indirect_war =
        indirect_read_since_barrier_ &&
        (pb.enh_src_has_indirect ||
         (pb.has_legacy_transition && (pb.legacy_src_stage & VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT) != 0));
    if (barrier_wants_indirect_war) {
        // Carry DRAW_INDIRECT WAR onto every writable domain not yet ordered after earlier indirect reads; emit_dep()
        // clears whichever domains this narrowed barrier actually covers and leaves the rest owed in owed_prods_[].
        for (uint32_t d = 0; d < kNumDoms; ++d)
            if (indirect_war_owed_ & (1u << d))
                owed_prods_[d] |= kProdIndirectRead;
    }
    const bool need_indirect_war = ((owed_for_ci & kProdIndirectRead) != 0) ||
                                   (barrier_wants_indirect_war && (indirect_war_owed_ & ci.domains) != 0);
    const bool nrt = ctx_.supports_native_rt();
    const bool nrt_maint1 = ctx_.supports_native_rt_maintenance1();
    if (src_prods == 0) {
        if (need_seg_entry) {
            // Fuse a leading guest barrier at segment entry with the deferred cross-list segment-entry barrier
            // into one narrow consumer-scoped barrier (zero ALL_COMMANDS, zero MEMORY_READ, zero double drain).
            VkPipelineStageFlags2 ss = 0, ds = 0;
            VkAccessFlags2 sa = 0, da = 0;
            seg_entry_src(compute_family_, nrt, nrt_maint1, ss, sa);
            if (need_indirect_war)
                ss |= VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
            consumer_to_dst(ci, compute_family_, nrt, ds, da);
            if (pb.has_legacy_transition) {
                ss |= pb.legacy_src_stage;
                sa |= pb.legacy_src_access;
                ds |= pb.legacy_dst_stage;
                da |= pb.legacy_dst_access;
            }
            if ((ci.domains & kDomAttachment) && (stored_count_ > 0 || stored_overflow_)) {
                ds |= VK_PIPELINE_STAGE_2_CLEAR_BIT;
                da |= VK_ACCESS_2_TRANSFER_WRITE_BIT;
            }
            sanitize_for_queue(ss, sa, compute_family_);
            sanitize_for_queue(ds, da, compute_family_);
            emit_dep(ss, sa, ds, da, 8u);
            retire_covered_aux_state(ss, sa, ds, da);
            seg_entry_owed_ &= ~ci.domains;
            seg_entry_emitted_ = true;
            if (ci.domains & kDomIndirect) {
                deferred_indirect_prods_ = 0;
            } else if (deferred_indirect_prods_ != 0) {
                if (!pb.indirect_affected && !pb.has_generic)
                    defer_indirect(0, pb.buffers);
                else
                    require_deferred_indirect();
            }
            if (pb.has_alias_handoff)
                ++census_.alias_handoff_narrow;
            ++tel_coalesced_;
            ++tel_seg_entry_narrow_;
            return;
        }
        if (need_indirect_war) {
            // Preserve WAR ordering after an earlier ExecuteIndirect read even when no new write ran since the
            // previous barrier (e.g. ExecuteIndirect -> disjoint CS->CS barrier -> EXECUTE_INDIRECT->CS barrier).
            VkPipelineStageFlags2 ss = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
            VkAccessFlags2 sa = 0;
            VkPipelineStageFlags2 ds = 0;
            VkAccessFlags2 da = 0;
            consumer_to_dst(ci, compute_family_, nrt, ds, da);
            if (pb.has_legacy_transition) {
                ss |= pb.legacy_src_stage;
                sa |= pb.legacy_src_access;
                ds |= pb.legacy_dst_stage;
                da |= pb.legacy_dst_access;
            }
            sanitize_for_queue(ss, sa, compute_family_);
            sanitize_for_queue(ds, da, compute_family_);
            emit_dep(ss, sa, ds, da, 4u);
            retire_covered_aux_state(ss, sa, ds, da);
            if (ci.domains & kDomIndirect) {
                deferred_indirect_prods_ = 0;
            } else if (deferred_indirect_prods_ != 0) {
                if (!pb.indirect_affected && !pb.has_generic)
                    defer_indirect(0, pb.buffers);
                else
                    require_deferred_indirect();
            }
            ++stats_.barriers_emitted;
            ++tel_narrow_;
            ++tel_prod_narrow_;
            if (pb.has_alias_handoff)
                ++census_.alias_handoff_narrow;
            return;
        }
        if (!work_since_barrier_) {
            // begin_segment_work() or a prior barrier already synchronized all preceding work with zero
            // intervening GPU commands in this segment. Preserve any newly-published indirect spans so B3a's
            // deferred_indirect_prods_ chain still catches a later ExecuteIndirect, and never drop pending
            // UNDEFINED -> GENERAL alias hand-off layout transitions.
            if (deferred_indirect_prods_ != 0) {
                if (!pb.indirect_affected && !pb.has_generic)
                    defer_indirect(0, pb.buffers);
                else
                    require_deferred_indirect();
            }
            if (!pending_handoff_images_.empty()) {
                flush_pending_handoffs_only(ci);
                return;
            }
            ++tel_coalesced_;
            return;
        }
        // Some GPU work ran since the last barrier without a classified producer bit: never drop it.
        full_dependency_now(FullBarrierCause::Unclass);
        return;
    }

    // Named, non-aliased buffer writes only owe argument visibility on the specified ranges.
    // Non-aliased image-only barriers cannot publish an indirect buffer. Global, split and
    // unresolved barriers, and explicit transitions to INDIRECT_ARGUMENT, keep the full obligation.
    const bool scoped_indirect = !pb.indirect_affected && !pb.has_generic;
    const bool keep_ind = ci.keep_indirect_clear || scoped_indirect;
    // Fast path 1: pure Legacy UAV or resolved EnhancedBuffer/EnhancedTexture barrier before a direct compute dispatch
    // (or before an ExecuteIndirect whose argument buffer is proven disjoint from the barrier's named resources). Stays
    // on the 0.32 us Blackwell QMD fast path (zero ALL_COMMANDS, zero DRAW_INDIRECT FE WFI, zero MEMORY_READ; emit_dep
    // adds the descriptor heap reads, see with_heap_reads).
    if (!need_seg_entry && !need_indirect_war && (pb.has_uav || pb.has_enhanced_buffer || pb.has_enhanced_texture) &&
        !pb.has_legacy_transition && !pb.has_generic && ci.compute_only_dispatch) {
        const uint8_t uav_src = unbarriered_prods_ | owed_prods_[kDomIdxCompute];
        if (uav_src == kProdCompute) {
            emit_compute_dep();
            ++stats_.barriers_emitted;
            ++stats_.compute_barriers;
            stats_.compute_barriers_after_one += dispatches_since_dependency_ == 1;
        } else {
            VkPipelineStageFlags2 ss = 0;
            VkAccessFlags2 sa = 0;
            producers_to_src(uav_src, compute_family_, ss, sa);
            emit_dep(ss, sa, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                     VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                         (nrt ? VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR : 0ull),
                     4u);
            ++stats_.barriers_emitted;
        }
        ++tel_narrow_;
        ++tel_uav_narrow_;
        if (pb.has_alias_handoff)
            ++census_.alias_handoff_narrow;
        owed_prods_[kDomIdxCompute] = 0;
        for (uint32_t d = 0; d < kNumDoms; ++d)
            if (d != kDomIdxCompute && !(keep_ind && d == kDomIdxIndirect))
                owed_prods_[d] |= unbarriered_prods_;
        if (keep_ind) {
            defer_indirect(unbarriered_prods_, pb.buffers);
        } else {
            require_deferred_indirect();
        }
        unbarriered_prods_ = 0;
        work_since_barrier_ = false;
        dispatches_since_dependency_ = 0;
        if (__builtin_expect(uav_barrier_elision_, 1))
            clear_unbarriered_cs();
        return;
    }

    // Paths 2 & 3: Narrow to the union of active producer->consumer domains and any explicit legacy
    // D3D12_RESOURCE_STATES transition masks (zero ALL_COMMANDS, zero MEMORY_READ; heap reads as in emit_dep).
    VkPipelineStageFlags2 ss = 0, ds = 0;
    VkAccessFlags2 sa = 0, da = 0;
    producers_to_src(src_prods, compute_family_, ss, sa);
    if (need_indirect_war)
        ss |= VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
    if (need_seg_entry) {
        VkPipelineStageFlags2 es = 0;
        VkAccessFlags2 ea = 0;
        seg_entry_src(compute_family_, nrt, nrt_maint1, es, ea);
        ss |= es;
        sa |= ea;
    }
    consumer_to_dst(ci, compute_family_, nrt, ds, da);
    if (pb.has_legacy_transition) {
        ss |= pb.legacy_src_stage;
        sa |= pb.legacy_src_access;
        ds |= pb.legacy_dst_stage;
        da |= pb.legacy_dst_access;
        if (pb.legacy_src_has_rt && stored_had_transfer_clear_) {
            ss |= VK_PIPELINE_STAGE_2_CLEAR_BIT;
            sa |= VK_ACCESS_2_TRANSFER_WRITE_BIT;
        }
    }
    if ((ci.domains & kDomAttachment) && (stored_count_ > 0 || stored_overflow_)) {
        // Retire tracked stored attachments in this barrier so begin_rendering()'s order_attachments() does not emit a
        // redundant back-to-back barrier immediately after flush_barrier().
        ds |= VK_PIPELINE_STAGE_2_CLEAR_BIT;
        da |= VK_ACCESS_2_TRANSFER_WRITE_BIT;
    }
    sanitize_for_queue(ss, sa, compute_family_);
    sanitize_for_queue(ds, da, compute_family_);
    emit_dep(ss, sa, ds, da, need_seg_entry ? 8u : 4u, /*include_handoffs=*/true);
    retire_covered_aux_state(ss, sa, ds, da);
    if (need_seg_entry) {
        seg_entry_owed_ &= ~ci.domains;
        seg_entry_emitted_ = true;
        ++tel_seg_entry_narrow_;
    }
    ++stats_.barriers_emitted;
    ++tel_narrow_;
    if (pb.has_alias_handoff)
        ++census_.alias_handoff_narrow;
    if (pb.has_legacy_transition && !pb.has_generic && !pb.has_uav && !pb.has_enhanced_buffer) {
        ++tel_state_narrow_;
    } else if (ci.compute_only_dispatch && src_prods == kProdCompute && !pb.has_legacy_transition && !need_seg_entry &&
               !need_indirect_war) {
        ++stats_.compute_barriers;
        stats_.compute_barriers_after_one += dispatches_since_dependency_ == 1;
        ++tel_uav_narrow_;
    } else {
        ++tel_prod_narrow_;
    }
    for (uint32_t d = 0; d < kNumDoms; ++d) {
        if (ci.domains & (1u << d))
            owed_prods_[d] = 0;
        else if (!(keep_ind && d == kDomIdxIndirect))
            owed_prods_[d] |= unbarriered_prods_;
    }
    if (ci.domains & kDomIndirect) {
        deferred_indirect_prods_ = 0;
    } else if (keep_ind) {
        defer_indirect(unbarriered_prods_, pb.buffers);
    } else {
        require_deferred_indirect();
    }
    unbarriered_prods_ = 0;
    work_since_barrier_ = false;
    dispatches_since_dependency_ = 0;
    if (__builtin_expect(uav_barrier_elision_, 1) && (ci.domains & kDomCompute) != 0 &&
        ((src_prods & kProdCompute) != 0 || need_seg_entry))
        clear_unbarriered_cs();
}

void Translator::settle_owed_dependency(const ConsumerInfo& ci, VkPipelineStageFlags2 extra_src) {
    if (ci.domains == 0)
        return;
    uint8_t owed_domains = seg_entry_owed_ & ci.domains;
    const bool need_seg_entry = owed_domains != 0;
    uint8_t src_prods = 0;
    for (uint32_t d = 0; d < kNumDoms; ++d) {
        if ((ci.domains & (1u << d)) && owed_prods_[d]) {
            src_prods |= owed_prods_[d];
            owed_domains |= 1u << d;
        }
    }
    if (__builtin_expect(!owed_domains, 1))
        return;
    ConsumerInfo dst = ci;
    // All requested domains outside owed_domains have already acquired these writes. An explicit execution
    // dependency (extra_src) still orders every requested destination.
    if (!extra_src)
        dst.domains = owed_domains;
    if (dst.domains & kDomIndirect)
        src_prods |= deferred_indirect_prods_;
    end_rendering(); // ends any active pass & flushes breadcrumbs; a dependency may not be inside rendering
    if (ci.force_full || conservative_barriers_) {
        if (src_prods == 0 && need_seg_entry) {
            emit_dep(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                     0u, /*include_handoffs=*/false);
            stored_count_ = 0;
            stored_overflow_ = false;
            stored_had_color_ = false;
            stored_had_depth_ = false;
            stored_had_transfer_clear_ = false;
            marker_written_ = false;
            written_marker_count_ = 0;
            written_marker_overflow_ = false;
            copy_ran_since_barrier_ = false;
            forget_copies();
            dependency_is_full();
            seg_entry_owed_ = 0;
            seg_entry_emitted_ = true;
            return;
        }
        auto saved_handoffs = std::move(pending_handoff_images_);
        pending_handoff_images_.clear();
        full_dependency_now(FullBarrierCause::Global);
        pending_handoff_images_ = std::move(saved_handoffs);
        return;
    }
    VkPipelineStageFlags2 ss = 0, ds = 0;
    VkAccessFlags2 sa = 0, da = 0;
    const bool nrt = ctx_.supports_native_rt();
    const bool nrt_maint1 = ctx_.supports_native_rt_maintenance1();
    if (src_prods != 0)
        producers_to_src(src_prods, compute_family_, ss, sa);
    if (need_seg_entry) {
        VkPipelineStageFlags2 es = 0;
        VkAccessFlags2 ea = 0;
        seg_entry_src(compute_family_, nrt, nrt_maint1, es, ea);
        ss |= es;
        sa |= ea;
    }
    ss |= extra_src;
    consumer_to_dst(dst, compute_family_, nrt, ds, da);
    if ((dst.domains & kDomAttachment) && (stored_count_ > 0 || stored_overflow_)) {
        ds |= VK_PIPELINE_STAGE_2_CLEAR_BIT;
        da |= VK_ACCESS_2_TRANSFER_WRITE_BIT;
    }
    sanitize_for_queue(ss, sa, compute_family_);
    sanitize_for_queue(ds, da, compute_family_);
    emit_dep(ss, sa, ds, da, need_seg_entry ? 8u : 4u, /*include_handoffs=*/false);
    retire_covered_aux_state(ss, sa, ds, da);
    for (uint32_t d = 0; d < kNumDoms; ++d)
        if (ci.domains & (1u << d))
            owed_prods_[d] = 0;
    if (dst.domains & kDomIndirect)
        deferred_indirect_prods_ = 0;
    if (need_seg_entry) {
        seg_entry_owed_ &= ~ci.domains;
        seg_entry_emitted_ = true;
        ++tel_seg_entry_narrow_;
    }
    if (src_prods != 0) {
        ++stats_.barriers_emitted;
        ++tel_narrow_;
        ++tel_prod_narrow_;
    }
    if (__builtin_expect(uav_barrier_elision_, 1) && (dst.domains & kDomCompute) != 0 &&
        ((src_prods & kProdCompute) != 0 || need_seg_entry))
        clear_unbarriered_cs();
}

void Translator::emit_dep(VkPipelineStageFlags2 ss, VkAccessFlags2 sa, VkPipelineStageFlags2 ds, VkAccessFlags2 da,
                          uint32_t barrier_tag, bool include_handoffs) {
    if (__builtin_expect(!cb_open_, 0)) {
        if (finishing_elidable_tail_) {
            seg_cb_content_ |= Recording::kSegCbBarrier;
            return;
        }
        ensure_cb_open();
    }
    uint32_t bq = UINT32_MAX;
    if (__builtin_expect(profile_barriers_ && !rendering_, 0)) {
        bq = profile_alloc_pair().second;
        profile_stamp(bq);
    }
    da = with_heap_reads(ds, da);
    const bool had_handoff = include_handoffs && !pending_handoff_images_.empty();
    if (__builtin_expect(!had_handoff, 1)) {
        record_cmd(dependency, ss, sa, ds, da);
    } else {
        emit_pending_handoffs(ss, sa, ds, da);
    }
    seg_cb_content_ |= Recording::kSegCbBarrier;
    if ((ss & (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT)) != 0) {
        uint8_t covered = 0;
        if ((ds & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) != 0) {
            covered = kDomAll;
        } else {
            if ((ds & VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) != 0)
                covered |= kDomCompute;
            const bool all_gfx = (ds & VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT) != 0;
            if (all_gfx || (ds & kGraphicsShaderStages) == kGraphicsShaderStages)
                covered |= kDomGfxShader;
            constexpr VkPipelineStageFlags2 kAttStages = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                                                         VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                                                         VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
            if (all_gfx || (ds & kAttStages) == kAttStages)
                covered |= kDomAttachment;
            if ((ds & VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT) == VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT)
                covered |= kDomTransfer | kDomClear;
            else if ((ds & VK_PIPELINE_STAGE_2_CLEAR_BIT) != 0)
                covered |= kDomClear;
        }
        indirect_war_owed_ &= uint8_t(~covered);
        bool all_remaining_promoted = true;
        for (uint32_t d = 0; d < kNumDoms; ++d) {
            if (covered & (1u << d))
                owed_prods_[d] &= uint8_t(~kProdIndirectRead);
            else if ((indirect_war_owed_ & (1u << d)) && (owed_prods_[d] & kProdIndirectRead) == 0)
                all_remaining_promoted = false;
        }
        if (all_remaining_promoted) {
            // Every uncovered writable domain already carries kProdIndirectRead in owed_prods_[d], so clear active
            // indirect-read spans/flag immediately without dropping owed WAR for other domains.
            indirect_read_since_barrier_ = false;
            indirect_war_owed_ = 0;
            indirect_read_spans_.count = 0;
            indirect_read_spans_overflow_ = false;
        }
    }
    if (__builtin_expect(bq != UINT32_MAX, 0)) {
        profile_stamp(bq + 1);
        Recording::ProfileOp op{};
        op.kind = Recording::kProfileBarrier;
        op.dim0 = barrier_tag;
        // dim1/dim2 keep low 32 bits for backward compatibility; rt_w/rt_h hold upper 32 bits (e.g.
        // VK_PIPELINE_STAGE_2_COPY_BIT = 0x100000000, CLEAR_BIT = 0x200000000) and stage_hash[1..2] carry the full
        // 64-bit src/dst stage masks directly (pso_hash & stage_hash[0] stay 0 so BARRIER keeps its site name).
        op.dim1 = uint32_t(ss);
        op.dim2 = uint32_t(ds);
        op.rt_w = uint32_t(ss >> 32);
        op.rt_h = uint32_t(ds >> 32);
        op.stage_hash[1] = static_cast<uint64_t>(ss);
        op.stage_hash[2] = static_cast<uint64_t>(ds);
        op.wg0 = (ds & VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT) ? 1u : 0u;
        op.wg1 = ((ss | ds) & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) ? 1u : 0u;
        op.wg2 =
            (ss == VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT && ds == VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) ? 1u : 0u;
        op.ts_begin = bq;
        op.ts_end = bq + 1;
        op.pass_id = cur_pass_id_;
        rec_->profile_ops.push_back(op);
    }
    if (__builtin_expect(RuntimeInvariants::enabled(), 0))
        inv_on_barrier_cold(ss, sa, ds, da);
}

void dependency(VkCommandBuffer cmd, VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) {
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = src_stage;
    mb.srcAccessMask = src_access;
    mb.dstStageMask = dst_stage;
    mb.dstAccessMask = dst_access;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &dep);
}

void Translator::emit_full_dep() {
    emit_dep(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
             VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, 1u);
}

void Translator::emit_compute_dep() {
    emit_dep(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
             VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT, 2u);
}

void Translator::defer_indirect(uint8_t producers, const BarrierBufferRanges& buffers) noexcept {
    if (!deferred_indirect_prods_)
        deferred_indirect_ranges_.count = 0;
    // Retain the source stages even for an image barrier: a later global barrier may
    // publish an earlier write by the same producer to an entirely different buffer.
    deferred_indirect_prods_ |= producers;
    for (uint8_t i = 0; i < buffers.count; ++i) {
        if (!deferred_indirect_ranges_.add(buffers.spans[i])) {
            require_deferred_indirect();
            return;
        }
    }
}

void Translator::require_deferred_indirect() noexcept {
    owed_prods_[kDomIdxIndirect] |= deferred_indirect_prods_;
    deferred_indirect_prods_ = 0;
}

bool Translator::all_synced_no_work() const noexcept {
    if (unbarriered_prods_ != 0 || work_since_barrier_ || seg_entry_owed_ != 0 || deferred_indirect_prods_ != 0 ||
        deferred_cs_pending_ || indirect_read_since_barrier_ || indirect_war_owed_ != 0 || stored_count_ != 0 ||
        stored_overflow_ || marker_written_ || copy_ran_since_barrier_ || pending_clear_count_ != 0)
        return false;
    for (uint32_t d = 0; d < kNumDoms; ++d)
        if (owed_prods_[d] != 0)
            return false;
    return true;
}

void Translator::full_dependency_now(FullBarrierCause cause) {
    emit_full_dep();
    stored_count_ = 0;
    stored_overflow_ = false;
    stored_had_color_ = false;
    stored_had_depth_ = false;
    stored_had_transfer_clear_ = false;
    marker_written_ = false;
    written_marker_count_ = 0;
    written_marker_overflow_ = false;
    copy_ran_since_barrier_ = false;
    forget_copies();
    dependency_is_full();
    seg_entry_owed_ = 0;
    seg_entry_emitted_ = true;
    ++stats_.barriers_emitted;
    ++tel_full_;
    switch (cause) {
    case FullBarrierCause::AliasDiscard:
        ++census_.full_alias_discard;
        break;
    case FullBarrierCause::Unclass:
        ++census_.full_unclass;
        break;
    case FullBarrierCause::Global:
        ++census_.full_global;
        break;
    case FullBarrierCause::Close:
        ++census_.full_close;
        break;
    }
}

void Translator::clear_indirect_reads() noexcept {
    indirect_read_since_barrier_ = false;
    indirect_war_owed_ = 0;
    for (uint32_t d = 0; d < kNumDoms; ++d)
        owed_prods_[d] &= uint8_t(~kProdIndirectRead);
    indirect_read_spans_.count = 0;
    indirect_read_spans_overflow_ = false;
}
void Translator::dependency_is_full() {
    unbarriered_prods_ = 0;
    deferred_indirect_prods_ = 0;
    clear_indirect_reads();
    for (uint32_t d = 0; d < kNumDoms; ++d)
        owed_prods_[d] = 0;
    work_since_barrier_ = false;
    dispatches_since_dependency_ = 0;
    if (__builtin_expect(uav_barrier_elision_, 1)) {
        clear_deferred_cs();
        clear_unbarriered_cs();
    }
}

void Translator::begin_segment_work() {
    last_work_ = 0;
    if (__builtin_expect(RuntimeInvariants::enabled(), 0))
        inv_reset_segment_cold();
    dependency_is_full();
    if (__builtin_expect(conservative_barriers_, 0)) {
        emit_full_dep();
        seg_entry_owed_ = 0;
        seg_entry_emitted_ = true;
        return;
    }
    seg_entry_owed_ = kDomAll;
    seg_entry_emitted_ = false;
}

} // namespace host::gfx::xlat_detail
