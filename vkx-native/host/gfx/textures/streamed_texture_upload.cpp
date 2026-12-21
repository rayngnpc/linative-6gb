#include "gfx/textures/streamed_texture_manager.h"
#include "gfx/vk_backend.h"

#include "diag/diag.h"
#include "gfx/gfx_abi.h"
#include "gfx/memory/gpu_memory.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <unordered_set>

namespace host::gfx::textures {

namespace {

uint32_t lowest_set_bit(uint32_t mask) noexcept {
    return mask ? static_cast<uint32_t>(__builtin_ctz(mask)) : 32u;
}

} // namespace

void StreamedTextureManager::flush_pending_uploads() {
    if (!initialized_)
        return;

    std::vector<Image*> destroy_images;
    std::vector<Image*> release_refs;
    std::vector<DetileBuffer> recycle_bufs;
    std::vector<PendingSlotSync> slot_syncs;
    std::vector<NewlyRetiredImage> newly_retired;
    bool freed_staging = false;
    bool wake_shrink = false;

    {
        std::lock_guard<std::mutex> flk(flush_mu_);
        if (!initialized_)
            return;

        struct ImageCreateSpec {
            uint64_t texture_ptr = 0;
            uint64_t entry_generation = 0;
            uint64_t backing_va = 0;
            std::shared_ptr<const StreamedLayoutMeta> meta;
            uint32_t new_first_mip = 0;
            uint64_t evict_epoch = 0;
            uint64_t swap_epoch = 0;
            Image* src_img = nullptr; // retained ref to old/current latest image (may be null for initial upload)
            Image* new_img = nullptr; // newly created right-sized dense image (owns 1 ref)
            bool is_shrink = false;
            bool accepted = false;
        };

        struct CopyOp {
            Image* src = nullptr;
            Image* dst = nullptr;
            std::shared_ptr<const StreamedLayoutMeta> meta;
        };

        struct UploadSnapshot {
            uint64_t texture_ptr = 0;
            uint64_t entry_generation = 0;
            uint64_t evict_epoch = 0;
            Image* img = nullptr; // target image (either existing latest_image or new_img from create_specs)
            std::shared_ptr<const StreamedLayoutMeta> meta;
            DetileSource src{};
            bool is_coalesced = false;
            std::vector<uint8_t> coalesced_bytes;
            std::vector<CoalescedPiece> coalesced_pieces;
            uint64_t coalesced_total_bytes = 0;
            uint32_t dst_mip_offset = 0;
            uint32_t full_mip_mask = 0;
            uint32_t first_layer = 0;
            uint32_t layer_count = 1;
            uint32_t written_mip_mask = 0;
            bool direct_storage = false;
            size_t create_spec_idx = SIZE_MAX;
        };

        std::vector<ImageCreateSpec> create_specs;
        std::vector<UploadSnapshot> planned_snaps;
        std::vector<StagingChunk> batch_staging;
        struct CancelledShrink {
            uint64_t texture_ptr = 0;
            uint64_t entry_generation = 0;
        };
        std::vector<Image*> batch_retained_images;
        std::unordered_set<Image*> retained_set;
        std::vector<CancelledShrink> cancelled_shrinks;
        std::function<void()> after_create_hook;

        auto retain_for_batch = [&](Image* img) -> bool {
            if (!img)
                return false;
            if (retained_set.find(img) != retained_set.end())
                return true;
            if (!img->try_retain())
                return false;
            retained_set.insert(img);
            batch_retained_images.push_back(img);
            return true;
        };

        // Section 1 (under mu_): Reclaim finished work, plan uploads, identify textures needing a new right-sized
        // image (initial upload, rank-up, or ready rank-down shrink), and snapshot inputs by value.
        {
            std::lock_guard<std::mutex> lk(mu_);
            const uint64_t hw_detile = poll_detile_timeline_locked();
            const uint64_t hw_consumer = ctx_.completed_serial();
            bool dummy_wake = false;
            reclaim_completed_locked(hw_detile, hw_consumer, destroy_images, release_refs, recycle_bufs, slot_syncs,
                                     newly_retired, freed_staging, dummy_wake);
            after_create_hook = test_after_create_hook_;

            std::vector<PendingChunk> drained;
            drained.swap(pending_chunks_);

            std::unordered_map<uint64_t, size_t> tex_create_idx;
            std::unordered_set<uint64_t> uploaded_ptrs;

            if (!drained.empty()) {
                std::vector<PlanChunkInput> plan_inputs;
                plan_inputs.reserve(drained.size());
                for (const PendingChunk& pc : drained) {
                    plan_inputs.push_back(PlanChunkInput{pc.tag, pc.entry_generation,
                                                         static_cast<const uint8_t*>(pc.chunk.host_ptr),
                                                         pc.chunk.byte_size, pc.chunk.bda});
                }

                std::unordered_map<uint64_t, PlannerEntryState> planner_states;
                auto find_entry = [&](uint64_t tex_ptr) -> PlannerEntryState* {
                    if (auto sit = planner_states.find(tex_ptr); sit != planner_states.end())
                        return &sit->second;
                    auto lit = live_.find(tex_ptr);
                    if (lit == live_.end())
                        return nullptr;
                    StreamedEntry& e = *lit->second;
                    PlannerEntryState st{};
                    st.texture_ptr = e.texture_ptr;
                    st.generation = e.generation;
                    st.layout = &e.layout;
                    st.meta = e.meta.get();
                    st.resident_mip_mask = e.resident_mip_mask;
                    st.pending_evict_mip_mask = e.pending_evict_mask();
                    st.per_slice_resident_mask =
                        e.per_slice_resident_mask.empty() ? nullptr : &e.per_slice_resident_mask;
                    st.partial_spans = &e.partial_spans;
                    auto [ins_it, _] = planner_states.emplace(tex_ptr, st);
                    return &ins_it->second;
                };

                UploadPlanResult plan_res =
                    plan_streamed_uploads(plan_inputs, find_entry, /*defer_coalesce_copy=*/true);

                // If an arriving upload overlapped a pending shrink, cancel the shrink cleanly while keeping its
                // evict mask active in `inflight_cancel_evict_mask` until this batch's detile submission updates
                // `streamed_detile_serial` / `upload_ready_serial`. That prevents any concurrent `publish_view_slot`
                // or reclaim retry from exposing the finer mips with an older detile wait.
                for (const auto& [tex_ptr, st] : planner_states) {
                    if (auto lit = live_.find(tex_ptr); lit != live_.end()) {
                        StreamedEntry& e = *lit->second;
                        if (e.pending_shrink_min_mip != 0 && st.evict_overlapped) {
                            const uint32_t limit = std::min(e.pending_shrink_min_mip, e.meta ? e.meta->mips : 32u);
                            const uint32_t cancel_mask = (limit >= 32u) ? ~0u : ((1u << limit) - 1u);
                            e.pending_shrink_min_mip = 0;
                            pending_shrink_ptrs_.erase(tex_ptr);
                            e.inflight_cancel_evict_mask |= cancel_mask;
                            ++stats_.evict_cancels;
                            cancelled_shrinks.push_back(CancelledShrink{tex_ptr, e.generation});
                        }
                    }
                }
                stats_.skipped_dead_reqs += plan_res.skipped_dead_reqs;
                stats_.shrunk_cube_uploads += plan_res.shrunk_cube_uploads;
                stats_.multi_chunk_mips_assembled += plan_res.multi_chunk_mips_assembled;

                for (size_t i = 0; i < drained.size(); ++i) {
                    if (i < plan_res.keep_input_for_batch.size() && plan_res.keep_input_for_batch[i]) {
                        batch_staging.push_back(drained[i].chunk);
                    } else {
                        release_staging_chunk_locked(drained[i].chunk, recycle_bufs);
                        freed_staging = true;
                    }
                }

                // Compute combined finest arriving mip per texture so multi-slice / multi-chunk uploads in one batch
                // create at most ONE new right-sized image per texture.
                std::unordered_map<uint64_t, uint32_t> batch_min_mip;
                for (const PlannedUpload& pu : plan_res.uploads) {
                    if (pu.full_mip_mask == 0)
                        continue;
                    const uint32_t fm = lowest_set_bit(pu.full_mip_mask);
                    auto [bit_it, ins] = batch_min_mip.emplace(pu.texture_ptr, fm);
                    if (!ins && fm < bit_it->second)
                        bit_it->second = fm;
                }

                for (PlannedUpload& pu : plan_res.uploads) {
                    auto lit = live_.find(pu.texture_ptr);
                    if (lit == live_.end() || lit->second->generation != pu.entry_generation || pu.full_mip_mask == 0)
                        continue;
                    StreamedEntry& e = *lit->second;
                    uploaded_ptrs.insert(e.texture_ptr);

                    Image* cur_latest = e.latest_image();
                    const uint32_t cur_first = cur_latest ? cur_latest->first_mip : e.meta->mips;
                    const uint32_t need_first = batch_min_mip[e.texture_ptr];

                    size_t spec_idx = SIZE_MAX;
                    if (!cur_latest || need_first < cur_first) {
                        auto cit = tex_create_idx.find(e.texture_ptr);
                        if (cit == tex_create_idx.end()) {
                            ImageCreateSpec spec{};
                            spec.texture_ptr = e.texture_ptr;
                            spec.entry_generation = e.generation;
                            spec.backing_va = e.backing_va;
                            spec.meta = e.meta;
                            spec.new_first_mip = std::min(cur_first, need_first);
                            spec.evict_epoch = e.evict_epoch;
                            spec.src_img = cur_latest;
                            spec.is_shrink = false;
                            if (cur_latest && !retain_for_batch(cur_latest))
                                continue;
                            ++e.inflight_create_count;
                            spec_idx = create_specs.size();
                            tex_create_idx.emplace(e.texture_ptr, spec_idx);
                            create_specs.push_back(std::move(spec));
                        } else {
                            spec_idx = cit->second;
                        }
                    } else {
                        if (!retain_for_batch(cur_latest))
                            continue;
                    }

                    UploadSnapshot snap{};
                    snap.texture_ptr = e.texture_ptr;
                    snap.entry_generation = e.generation;
                    snap.evict_epoch = e.evict_epoch;
                    snap.img = (spec_idx == SIZE_MAX) ? cur_latest : nullptr;
                    snap.meta = e.meta;
                    snap.src.desc = pu.xg_desc;
                    snap.src.first_mip = 0;
                    snap.src.mip_mask = pu.full_mip_mask >> pu.dst_mip_offset;
                    snap.src.first_layer = pu.first_layer;
                    snap.src.layer_count = pu.layer_count;
                    snap.src.tiled = pu.tiled_bda;
                    snap.src.tiled_base_offset = pu.tiled_base_offset;
                    snap.is_coalesced = (pu.source_kind == PlannedUpload::SourceKind::Coalesced);
                    if (snap.is_coalesced) {
                        snap.coalesced_bytes = std::move(pu.coalesced_bytes);
                        snap.coalesced_pieces = std::move(pu.coalesced_pieces);
                        snap.coalesced_total_bytes = pu.coalesced_total_bytes;
                    }
                    snap.dst_mip_offset = pu.dst_mip_offset;
                    snap.full_mip_mask = pu.full_mip_mask;
                    snap.first_layer = pu.first_layer;
                    snap.layer_count = pu.layer_count;
                    snap.create_spec_idx = spec_idx;
                    planned_snaps.push_back(std::move(snap));
                }
            }

            // Collect ready partial rank-down shrinks (entries not receiving an upload in this batch).
            for (uint64_t tex_ptr : pending_shrink_ptrs_) {
                if (uploaded_ptrs.count(tex_ptr) != 0)
                    continue;
                auto lit = live_.find(tex_ptr);
                if (lit == live_.end())
                    continue;
                StreamedEntry& e = *lit->second;
                if (e.pending_shrink_min_mip == 0 || e.pending_shrink_min_mip >= e.meta->mips)
                    continue;
                if (hw_consumer < e.pending_shrink_consumer_serial || hw_detile < e.upload_ready_serial)
                    continue;
                Image* cur_latest = e.latest_image();
                if (!cur_latest || e.pending_shrink_min_mip <= cur_latest->first_mip)
                    continue;
                if (!retain_for_batch(cur_latest))
                    continue;
                ImageCreateSpec spec{};
                spec.texture_ptr = e.texture_ptr;
                spec.entry_generation = e.generation;
                spec.backing_va = e.backing_va;
                spec.meta = e.meta;
                spec.new_first_mip = e.pending_shrink_min_mip;
                spec.evict_epoch = e.evict_epoch;
                spec.src_img = cur_latest;
                spec.is_shrink = true;
                ++e.inflight_create_count;
                create_specs.push_back(std::move(spec));
            }
        }

        // Section 2 (under flush_mu_, OFF mu_): Create new right-sized dense VkImages in one timed batch.
        uint32_t accepted_shrinks_in_batch = 0;
        if (!create_specs.empty()) {
            const uint64_t t0 = monotonic_ns();
            uint64_t created_count = 0;
            for (ImageCreateSpec& spec : create_specs) {
                spec.new_img = create_right_sized_image_unlocked(spec.texture_ptr, *spec.meta, spec.backing_va,
                                                                 spec.new_first_mip, 0);
                ++created_count;
            }
            const double create_ms = double(monotonic_ns() - t0) * 1e-6;
            if (after_create_hook)
                after_create_hook();

            // Section 2.5 (brief mu_ lock): Account newly created images and verify shrinks weren't cancelled,
            // rank-0 evicts didn't arrive during off-lock create, or entries detached while we were off mu_.
            std::lock_guard<std::mutex> lk(mu_);
            if (created_count > stats_.max_create_batch_count)
                stats_.max_create_batch_count = created_count;
            if (create_ms > stats_.max_create_batch_ms)
                stats_.max_create_batch_ms = create_ms;

            for (ImageCreateSpec& spec : create_specs) {
                note_image_created_locked(spec.new_img);
                auto lit = live_.find(spec.texture_ptr);
                bool valid = (lit != live_.end() && lit->second->generation == spec.entry_generation);
                if (valid) {
                    StreamedEntry& e = *lit->second;
                    if (e.inflight_create_count > 0)
                        --e.inflight_create_count;
                    if (spec.is_shrink) {
                        if (e.evict_epoch != spec.evict_epoch || e.pending_shrink_min_mip != spec.new_first_mip) {
                            valid = false;
                        } else {
                            e.pending_shrink_min_mip = 0;
                            pending_shrink_ptrs_.erase(spec.texture_ptr);
                            e.inflight_shrink_min_mip = spec.new_first_mip;
                            e.outgoing_shrink_floor_mip = std::max(e.outgoing_shrink_floor_mip, spec.new_first_mip);
                            e.post_shrink_written_mask = 0;
                            std::fill(e.post_shrink_per_slice_written_mask.begin(),
                                      e.post_shrink_per_slice_written_mask.end(), 0u);
                            spec.swap_epoch = ++e.swap_epoch;
                            ++accepted_shrinks_in_batch;
                            ++inflight_recording_shrinks_;
                        }
                    } else {
                        if (e.evict_epoch != spec.evict_epoch) {
                            valid = false;
                        } else {
                            spec.swap_epoch = ++e.swap_epoch;
                            e.latest_upgrade_epoch = std::max(e.latest_upgrade_epoch, spec.swap_epoch);
                            if (e.inflight_shrink_min_mip > spec.new_first_mip) {
                                // Apply the in-flight shrink's retained-plus-written trim IMMEDIATELY before clearing
                                // `inflight_shrink_min_mip`, so pre-shrink finer mips (e.g. mip 0 behind a 0->2 shrink
                                // + mip-1 upgrade) are never left falsely resident before shrink reclaim runs.
                                trim_resident_for_shrink_locked(
                                    e, mips_from_min_mip(e.inflight_shrink_min_mip, e.meta->mips));
                                e.inflight_shrink_min_mip = 0;
                            }
                        }
                    }
                }
                if (valid) {
                    spec.accepted = true;
                } else {
                    // Entry detached, shrink cancelled, or rank-0 evicted while off mu_: discard cleanly right away.
                    destroy_images.push_back(spec.new_img);
                    spec.new_img = nullptr;
                }
            }
        }

        // Bind accepted newly created images to snapshots, copy ops, and retained image list.
        std::vector<UploadSnapshot> storage_items;
        std::vector<UploadSnapshot> buffer_items;
        std::vector<CopyOp> copy_ops;
        std::vector<Image*> batch_touched_images;
        std::unordered_set<Image*> touched_set;
        auto track_touched = [&](Image* img) {
            if (img && touched_set.insert(img).second)
                batch_touched_images.push_back(img);
        };

        for (const ImageCreateSpec& spec : create_specs) {
            if (!spec.accepted || !spec.new_img)
                continue;
            retain_for_batch(spec.new_img);
            track_touched(spec.new_img);
            if (spec.src_img) {
                track_touched(spec.src_img);
                copy_ops.push_back(CopyOp{spec.src_img, spec.new_img, spec.meta});
            }
        }

        for (UploadSnapshot& snap : planned_snaps) {
            if (snap.create_spec_idx != SIZE_MAX) {
                const ImageCreateSpec& spec = create_specs[snap.create_spec_idx];
                if (!spec.accepted || !spec.new_img)
                    continue;
                snap.img = spec.new_img;
            }
            if (!snap.img)
                continue;
            track_touched(snap.img);
            snap.direct_storage = snap.img->direct_detile;
            (snap.direct_storage ? storage_items : buffer_items).push_back(std::move(snap));
        }

        const bool has_gpu_work = !storage_items.empty() || !buffer_items.empty() || !copy_ops.empty();
        if (!has_gpu_work) {
            if (!batch_staging.empty() || accepted_shrinks_in_batch > 0) {
                std::lock_guard<std::mutex> lk(mu_);
                for (const auto& c : batch_staging)
                    release_staging_chunk_locked(c, recycle_bufs);
                if (!batch_staging.empty()) {
                    batch_staging.clear();
                    freed_staging = true;
                }
                if (accepted_shrinks_in_batch > 0) {
                    inflight_recording_shrinks_ = (inflight_recording_shrinks_ > accepted_shrinks_in_batch)
                                                      ? (inflight_recording_shrinks_ - accepted_shrinks_in_batch)
                                                      : 0u;
                    if (inflight_recording_shrinks_ == 0)
                        reclaim_finish_cv_.notify_all();
                }
            }
            for (Image* img : batch_retained_images)
                release_refs.push_back(img);
        } else {
            // Section 2.75 (off mu_, under flush_mu_): Materialize coalesced multi-chunk mips directly into a single
            // staging slab (single copy from PartialSpan pieces with zero intermediate full-mip CPU buffer), plan
            // GPU detiles, and stage zero-VkImageView storage descriptors off the order lock; then serialize
            // UNDEFINED -> GENERAL claiming + bidirectional queue waits + submitter post under
            // ctx_.streamed_image_order_mutex() against concurrent guest submits touching streamed_managed images.
            std::vector<DetileBuffer> batch_detile_bufs;

            auto materialize_coalesced = [&](std::vector<UploadSnapshot>& items) {
                for (UploadSnapshot& item : items) {
                    if (!item.is_coalesced)
                        continue;
                    const uint64_t total_bytes =
                        item.coalesced_total_bytes ? item.coalesced_total_bytes : item.coalesced_bytes.size();
                    if (total_bytes == 0) {
                        item.src.mip_mask = 0;
                        continue;
                    }
                    uint8_t* dst_ptr = nullptr;
                    VkDeviceAddress dst_bda = 0;
                    StagingChunk slab_chunk{};
                    DetileBuffer fallback_buf{};
                    bool from_staging_pool = false;
                    if (alloc_staging_backing_unlocked(static_cast<size_t>(total_bytes), slab_chunk)) {
                        dst_ptr = static_cast<uint8_t*>(slab_chunk.host_ptr);
                        dst_bda = slab_chunk.bda;
                        from_staging_pool = true;
                    } else if (ctx_.detiler().acquire_buffer(total_bytes, /*host_visible=*/true, fallback_buf)) {
                        dst_ptr = static_cast<uint8_t*>(fallback_buf.map);
                        dst_bda = fallback_buf.address;
                    } else {
                        DIAG(gpu_streamed_tex_alloc_failed, "stage=multichunk_assemble tex=%#" PRIx64 " bytes=%" PRIu64,
                             item.texture_ptr, total_bytes);
                        item.src.mip_mask = 0;
                        item.coalesced_pieces.clear();
                        item.coalesced_bytes.clear();
                        continue;
                    }
                    if (!item.coalesced_pieces.empty()) {
                        for (const CoalescedPiece& p : item.coalesced_pieces) {
                            if (p.size > 0 && p.dst_offset + p.size <= total_bytes &&
                                p.src_offset + p.size <= p.bytes.size()) {
                                std::memcpy(dst_ptr + p.dst_offset, p.bytes.data() + p.src_offset,
                                            static_cast<size_t>(p.size));
                            }
                        }
                        item.coalesced_pieces.clear();
                    } else if (!item.coalesced_bytes.empty()) {
                        std::memcpy(dst_ptr, item.coalesced_bytes.data(), item.coalesced_bytes.size());
                        item.coalesced_bytes.clear();
                    }
                    item.src.tiled = dst_bda;
                    if (from_staging_pool)
                        batch_staging.push_back(slab_chunk);
                    else
                        batch_detile_bufs.push_back(fallback_buf);
                }
            };
            materialize_coalesced(storage_items);
            materialize_coalesced(buffer_items);

            // Prepare storage detile plan and GPU-staged descriptor-heap payload off streamed_image_order_mutex.
            std::vector<DetileSource> storage_srcs;
            DetilePlan storage_plan{};
            DetileBuffer storage_jobs{};
            uint32_t heap_first_slot = 0;
            uint64_t heap_slice_id = 0;
            uint64_t heap_desc_stage_off = 0;
            uint64_t heap_desc_stage_bytes = 0;
            std::vector<uint32_t> heap_output_slots;
            bool use_heap_for_storage = false;
            bool storage_mip_oob = false;
            if (!storage_items.empty()) {
                storage_srcs.reserve(storage_items.size());
                for (const UploadSnapshot& item : storage_items)
                    storage_srcs.push_back(item.src);
                storage_plan = ctx_.detiler().plan(storage_srcs);
                if (!storage_plan.outputs.empty()) {
                    const bool want_heap = ensure_heap_detile_ready_under_flush() &&
                                           !force_view_detile_for_test_.load(std::memory_order_acquire);
                    if (want_heap) {
                        const size_t n_out = storage_plan.outputs.size();
                        std::vector<VkImageViewUsageCreateInfo> vus(n_out);
                        std::vector<VkImageViewCreateInfo> vis(n_out);
                        bool cis_ok = true;
                        for (size_t i = 0; i < n_out; ++i) {
                            const DetileOutput& o = storage_plan.outputs[i];
                            const UploadSnapshot& item = storage_items[o.texture];
                            Image* img = item.img;
                            const uint32_t full_mip = item.dst_mip_offset + o.mip;
                            if (full_mip < img->first_mip || full_mip - img->first_mip >= img->mips) {
                                DIAG(gpu_streamed_tex_alloc_failed,
                                     "stage=detile_storage_mip_oob tex=%#" PRIx64 " full_mip=%u first_mip=%u mips=%u",
                                     item.texture_ptr, full_mip, img->first_mip, img->mips);
                                storage_mip_oob = true;
                                cis_ok = false;
                                break;
                            }
                            const uint32_t img_mip = full_mip - img->first_mip;
                            const bool volume = o.depth > 1 || item.src.desc.dimension == 4u;
                            const uint32_t eff_layer = volume ? 0u : o.layer;
                            if (!GpuDetiler::fill_storage_view_ci(img->image, volume, o.bytes_per_element, img_mip,
                                                                  eff_layer, vus[i], vis[i])) {
                                cis_ok = false;
                                break;
                            }
                        }
                        if (cis_ok && n_out <= UINT32_MAX &&
                            acquire_heap_ring_slots(static_cast<uint32_t>(n_out), heap_first_slot, heap_slice_id)) {
                            const uint32_t img_stride = ctx_.descriptor_heaps().image_stride();
                            heap_desc_stage_off = (storage_plan.jobs.size() + 15ull) & ~15ull;
                            heap_desc_stage_bytes = static_cast<uint64_t>(n_out) * img_stride;
                            if (ctx_.detiler().acquire_buffer(heap_desc_stage_off + heap_desc_stage_bytes,
                                                              /*host_visible=*/true, storage_jobs)) {
                                auto* desc_dst = static_cast<uint8_t*>(storage_jobs.map) + heap_desc_stage_off;
                                heap_output_slots.resize(n_out);
                                for (size_t i = 0; i < n_out; ++i) {
                                    ctx_.descriptor_heaps().encode_image_descriptor(&vis[i], /*storage=*/true,
                                                                                    desc_dst + i * img_stride);
                                    heap_output_slots[i] = heap_first_slot + static_cast<uint32_t>(i);
                                }
                                use_heap_for_storage = true;
                            } else {
                                release_heap_ring_slice(heap_slice_id,
                                                        last_hw_detile_atomic_.load(std::memory_order_acquire));
                                heap_slice_id = 0;
                                DIAG(gpu_streamed_tex_alloc_failed, "stage=detile_storage_jobs bytes=%" PRIu64,
                                     heap_desc_stage_off + heap_desc_stage_bytes);
                            }
                        }
                    }
                }
            }

            std::lock_guard<std::mutex> order_lk(ctx_.streamed_image_order_mutex());

            std::vector<Image*> new_images_for_barrier;
            std::vector<VkSemaphoreSubmitInfo> detile_waits;
            for (Image* img : batch_touched_images) {
                if (!img->initialized.load(std::memory_order_acquire))
                    new_images_for_barrier.push_back(img);
                // Collect bidirectional waits on ALL guest queues that have previously touched ANY concrete image in
                // this batch (both replacement copy sources and in-place detile destinations).
                for (uint32_t q = 0; q < ctx_.vk_queue_count(); ++q) {
                    const uint64_t ws = std::max(img->streamed_guest_serial[q],
                                                 img->last_writer_q_serial[q].load(std::memory_order_acquire));
                    if (ws == 0)
                        continue;
                    VkSemaphore tsem = ctx_.queue_timeline(q);
                    if (tsem != VK_NULL_HANDLE) {
                        VkSemaphoreSubmitInfo w{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
                        w.semaphore = tsem;
                        w.value = ws;
                        w.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                        detile_waits.push_back(w);
                    }
                }
            }

            VkCommandBuffer cmd = acquire_detile_cb_under_flush(0);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkBeginCommandBuffer(cmd, &bi);
            if (!use_heap_for_storage && (!storage_items.empty() || !buffer_items.empty()))
                ctx_.detiler().init_spare_layouts(cmd);

            // Transition every newly created right-sized image from UNDEFINED -> GENERAL.
            if (!new_images_for_barrier.empty()) {
                std::vector<VkImageMemoryBarrier2> pre_barriers;
                pre_barriers.reserve(new_images_for_barrier.size());
                for (Image* img : new_images_for_barrier) {
                    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                    b.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
                    b.srcAccessMask = VK_ACCESS_2_NONE;
                    b.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                    b.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    b.image = img->image;
                    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, img->mips, 0, img->layers};
                    pre_barriers.push_back(b);
                }
                VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                dep.imageMemoryBarrierCount = static_cast<uint32_t>(pre_barriers.size());
                dep.pImageMemoryBarriers = pre_barriers.data();
                vkCmdPipelineBarrier2(cmd, &dep);
            }

            // Copy retained mips GPU->GPU from old image -> new right-sized image.
            uint64_t batch_retained_copies = 0;
            if (!copy_ops.empty()) {
                std::vector<VkImageCopy2> regions;
                for (const CopyOp& cp : copy_ops) {
                    const StreamedLayoutMeta& meta = *cp.meta;
                    const uint32_t copy_start = std::max(cp.src->first_mip, cp.dst->first_mip);
                    regions.clear();
                    for (uint32_t m = copy_start; m < meta.mips; ++m) {
                        const uint32_t src_mip = m - cp.src->first_mip;
                        const uint32_t dst_mip = m - cp.dst->first_mip;
                        if (src_mip >= cp.src->mips || dst_mip >= cp.dst->mips)
                            continue;
                        VkImageCopy2 r{VK_STRUCTURE_TYPE_IMAGE_COPY_2};
                        r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, src_mip, 0, meta.layers};
                        r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, dst_mip, 0, meta.layers};
                        r.extent = {
                            std::max(1u, meta.width >> m),
                            std::max(1u, meta.height >> m),
                            meta.is_3d ? std::max(1u, meta.depth >> m) : 1u,
                        };
                        regions.push_back(r);
                    }
                    if (!regions.empty()) {
                        VkCopyImageInfo2 ci{VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2};
                        ci.srcImage = cp.src->image;
                        ci.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
                        ci.dstImage = cp.dst->image;
                        ci.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
                        ci.regionCount = static_cast<uint32_t>(regions.size());
                        ci.pRegions = regions.data();
                        vkCmdCopyImage2(cmd, &ci);
                        ++batch_retained_copies;
                    }
                }
                if (batch_retained_copies > 0 && (!storage_items.empty() || !buffer_items.empty())) {
                    VkMemoryBarrier2 c2d{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                    c2d.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                    c2d.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                    c2d.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT;
                    c2d.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
                    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                    dep.memoryBarrierCount = 1;
                    dep.pMemoryBarriers = &c2d;
                    vkCmdPipelineBarrier2(cmd, &dep);
                }
            }

            uint64_t batch_subresources = 0;
            uint64_t batch_heap_subresources = 0;
            uint64_t batch_detile_bytes = 0;
            bool batch_used_heap = false;
            bool batch_used_view = false;
            bool heaps_bound = false;

            if (!storage_plan.outputs.empty()) {
                if (use_heap_for_storage) {
                    // Zero-VkImageView GPU-staged descriptor-heap detile: copy encoded storage descriptors from the
                    // staging buffer into the reserved detile ring via vkCmdCopyBuffer + TRANSFER_WRITE ->
                    // COMPUTE/MEMORY_READ barrier (invalidating NVIDIA TIC cache across ring wraps) and dispatch once.
                    ctx_.descriptor_heaps().bind(cmd);
                    heaps_bound = true;

                    VkMemoryBarrier2 pre_desc{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                    pre_desc.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_HOST_BIT;
                    pre_desc.srcAccessMask =
                        VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT;
                    pre_desc.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                    pre_desc.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
                    VkDependencyInfo pre_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                    pre_dep.memoryBarrierCount = 1;
                    pre_dep.pMemoryBarriers = &pre_desc;
                    vkCmdPipelineBarrier2(cmd, &pre_dep);

                    const uint32_t img_stride = ctx_.descriptor_heaps().image_stride();
                    VkBufferCopy desc_copy{};
                    desc_copy.srcOffset = storage_jobs.offset + heap_desc_stage_off;
                    desc_copy.dstOffset = VkDeviceSize(heap_first_slot) * img_stride;
                    desc_copy.size = heap_desc_stage_bytes;
                    vkCmdCopyBuffer(cmd, storage_jobs.buffer, ctx_.descriptor_heaps().resource_buffer(), 1, &desc_copy);

                    VkMemoryBarrier2 post_desc{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                    post_desc.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                    post_desc.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                    post_desc.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                    post_desc.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
                    VkDependencyInfo post_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                    post_dep.memoryBarrierCount = 1;
                    post_dep.pMemoryBarriers = &post_desc;
                    vkCmdPipelineBarrier2(cmd, &post_dep);

                    ctx_.detiler().record_into_images_heap(cmd, storage_plan, storage_srcs, heap_output_slots,
                                                           storage_jobs);
                    for (const DetileOutput& o : storage_plan.outputs) {
                        UploadSnapshot& item = storage_items[o.texture];
                        item.written_mip_mask |= (1u << (item.dst_mip_offset + o.mip));
                    }
                    batch_detile_bufs.push_back(storage_jobs);
                    batch_subresources += storage_plan.outputs.size();
                    batch_heap_subresources += storage_plan.outputs.size();
                    batch_detile_bytes += storage_plan.linear_bytes;
                    batch_used_heap = true;
                } else if (!storage_mip_oob) {
                    // Fallback when descriptor-heap detile is unavailable or ring slots are exhausted: per-subresource
                    // cached storage VkImageViews + push-descriptor dispatches.
                    DetileBuffer jobs{};
                    if (ctx_.detiler().acquire_buffer(storage_plan.jobs.size(), /*host_visible=*/true, jobs)) {
                        std::vector<VkImageView> views;
                        views.reserve(storage_plan.outputs.size());
                        bool views_ok = true;
                        for (const DetileOutput& o : storage_plan.outputs) {
                            const UploadSnapshot& item = storage_items[o.texture];
                            Image* img = item.img;
                            const uint32_t full_mip = item.dst_mip_offset + o.mip;
                            if (full_mip < img->first_mip || full_mip - img->first_mip >= img->mips) {
                                DIAG(gpu_streamed_tex_alloc_failed,
                                     "stage=detile_storage_mip_oob tex=%#" PRIx64 " full_mip=%u first_mip=%u mips=%u",
                                     item.texture_ptr, full_mip, img->first_mip, img->mips);
                                views_ok = false;
                                break;
                            }
                            const uint32_t img_mip = full_mip - img->first_mip;
                            const uint32_t total_subs = img->layers * img->mips;
                            if (img->detile_views.size() < total_subs)
                                img->detile_views.resize(total_subs, VK_NULL_HANDLE);
                            const size_t slot = size_t(o.layer) * img->mips + img_mip;
                            if (img->detile_views[slot] == VK_NULL_HANDLE) {
                                img->detile_views[slot] = ctx_.detiler().create_storage_view(
                                    img->image, item.meta->is_3d, o.bytes_per_element, img_mip, o.layer);
                            }
                            if (img->detile_views[slot] == VK_NULL_HANDLE) {
                                DIAG(gpu_streamed_tex_alloc_failed,
                                     "stage=detile_storage_view tex=%#" PRIx64 " mip=%u layer=%u", item.texture_ptr,
                                     img_mip, o.layer);
                                views_ok = false;
                                break;
                            }
                            views.push_back(img->detile_views[slot]);
                        }
                        if (views_ok) {
                            ctx_.detiler().record_into_images_with_views(cmd, storage_plan, storage_srcs, views, jobs);
                            for (const DetileOutput& o : storage_plan.outputs) {
                                UploadSnapshot& item = storage_items[o.texture];
                                item.written_mip_mask |= (1u << (item.dst_mip_offset + o.mip));
                            }
                            batch_detile_bufs.push_back(jobs);
                            batch_subresources += storage_plan.outputs.size();
                            batch_detile_bytes += storage_plan.linear_bytes;
                            batch_used_view = true;
                        } else {
                            recycle_bufs.push_back(jobs);
                        }
                    } else {
                        DIAG(gpu_streamed_tex_alloc_failed, "stage=detile_storage_jobs bytes=%zu",
                             storage_plan.jobs.size());
                    }
                }
            }

            if (!buffer_items.empty()) {
                std::vector<DetileSource> srcs;
                srcs.reserve(buffer_items.size());
                for (const UploadSnapshot& item : buffer_items)
                    srcs.push_back(item.src);
                DetilePlan plan = ctx_.detiler().plan(srcs);
                if (!plan.outputs.empty()) {
                    DetileBuffer jobs{}, linear{};
                    if (ctx_.detiler().acquire_buffer(plan.jobs.size(), /*host_visible=*/true, jobs) &&
                        ctx_.detiler().acquire_buffer(plan.linear_bytes, /*host_visible=*/false, linear)) {
                        if (heaps_bound)
                            ctx_.detiler().record_heap(cmd, plan, srcs, jobs, linear.address);
                        else
                            ctx_.detiler().record(cmd, plan, srcs, jobs, linear.address);

                        VkMemoryBarrier2 mid{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                        mid.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                        mid.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                        mid.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                        mid.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
                        VkDependencyInfo mdep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                        mdep.memoryBarrierCount = 1;
                        mdep.pMemoryBarriers = &mid;
                        vkCmdPipelineBarrier2(cmd, &mdep);

                        for (const DetileOutput& o : plan.outputs) {
                            UploadSnapshot& item = buffer_items[o.texture];
                            const StreamedLayoutMeta& meta = *item.meta;
                            const uint32_t full_mip = item.dst_mip_offset + o.mip;
                            if (full_mip < item.img->first_mip || full_mip - item.img->first_mip >= item.img->mips)
                                continue;
                            const uint32_t img_mip = full_mip - item.img->first_mip;
                            const VkExtent3D texels{
                                std::max(1u, meta.width >> full_mip),
                                std::max(1u, meta.height >> full_mip),
                                meta.is_3d ? std::max(1u, meta.depth >> full_mip) : 1u,
                            };
                            VkBufferImageCopy r = o.region(texels);
                            r.imageSubresource.mipLevel = img_mip;
                            r.imageSubresource.baseArrayLayer = meta.is_3d ? 0u : o.layer;
                            r.imageSubresource.layerCount = 1;
                            vkCmdCopyBufferToImage(cmd, linear.buffer, item.img->image, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
                            item.written_mip_mask |= (1u << full_mip);
                        }
                        batch_detile_bufs.push_back(jobs);
                        batch_detile_bufs.push_back(linear);
                        batch_subresources += plan.outputs.size();
                        batch_detile_bytes += plan.linear_bytes;
                    } else {
                        DIAG(gpu_streamed_tex_alloc_failed, "stage=detile_buffer_alloc jobs=%zu linear=%" PRIu64,
                             plan.jobs.size(), plan.linear_bytes);
                        if (jobs.buffer)
                            recycle_bufs.push_back(jobs);
                        if (linear.buffer)
                            recycle_bufs.push_back(linear);
                    }
                }
            }

            VkMemoryBarrier2 post{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            post.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT;
            post.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
            post.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            post.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT;
            VkDependencyInfo pdep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            pdep.memoryBarrierCount = 1;
            pdep.pMemoryBarriers = &post;
            vkCmdPipelineBarrier2(cmd, &pdep);

            vkEndCommandBuffer(cmd);

            // Section 3 (under order_lk -> mu_): Commit pending images, per-generation masks, submitted mip masks,
            // upload serials, and post CB while still holding order_lk so no guest submit can interleave ahead of it.
            const uint64_t now_ns = monotonic_ns();
            {
                std::lock_guard<std::mutex> lk(mu_);
                const uint64_t s_detile = ++next_detile_serial_;
                std::vector<CompletedImageSwap> image_swaps;
                image_swaps.reserve(create_specs.size());

                for (Image* img : new_images_for_barrier) {
                    img->initialized.store(true, std::memory_order_release);
                    Image::atomic_max_u64(img->streamed_detile_serial, s_detile);
                }

                for (ImageCreateSpec& spec : create_specs) {
                    if (!spec.accepted || !spec.new_img)
                        continue;
                    spec.new_img->initialized.store(true, std::memory_order_release);
                    Image::atomic_max_u64(spec.new_img->streamed_detile_serial, s_detile);
                    // Propagate concrete per-generation residency for retained mips copied from spec.src_img ->
                    // new_img.
                    if (spec.src_img) {
                        Image::atomic_max_u64(spec.src_img->streamed_detile_read_serial, s_detile);
                        const uint32_t copy_start = std::max(spec.src_img->first_mip, spec.new_img->first_mip);
                        const uint32_t copy_keep = mips_from_min_mip(copy_start, spec.meta->mips);
                        spec.new_img->streamed_resident_mip_mask |=
                            (spec.src_img->streamed_resident_mip_mask & copy_keep);
                        if (spec.meta->layers > 1) {
                            if (spec.new_img->streamed_slice_mip_mask.size() < spec.meta->layers)
                                spec.new_img->streamed_slice_mip_mask.assign(spec.meta->layers, 0u);
                            for (uint32_t l = 0;
                                 l < spec.meta->layers && l < spec.src_img->streamed_slice_mip_mask.size(); ++l)
                                spec.new_img->streamed_slice_mip_mask[l] |=
                                    (spec.src_img->streamed_slice_mip_mask[l] & copy_keep);
                        }
                    }
                    auto lit = live_.find(spec.texture_ptr);
                    if (lit == live_.end() || lit->second->generation != spec.entry_generation ||
                        lit->second->evict_epoch != spec.evict_epoch) {
                        // Entry died or was rank-0 evicted while recording CB (applies to BOTH upgrades and shrinks so
                        // a partial shrink cannot undo a rank-0 eviction!).
                        if (lit != live_.end() && lit->second->generation == spec.entry_generation && spec.is_shrink &&
                            lit->second->inflight_shrink_min_mip == spec.new_first_mip) {
                            lit->second->inflight_shrink_min_mip = 0;
                        }
                        release_refs.push_back(spec.new_img);
                        spec.new_img = nullptr;
                        continue;
                    }
                    StreamedEntry& e = *lit->second;
                    if (e.pending_img != nullptr)
                        release_refs.push_back(e.pending_img);
                    // Ownership: `e.pending_img` takes `spec.new_img`'s creation ref; `image_swaps` takes +1 ref.
                    e.pending_img = spec.new_img;
                    spec.new_img->retain();
                    e.upload_ready_serial = std::max(e.upload_ready_serial, s_detile);
                    const uint32_t keep_mask =
                        spec.is_shrink ? mips_from_min_mip(spec.new_first_mip, e.meta->mips) : ~0u;
                    image_swaps.push_back(CompletedImageSwap{spec.texture_ptr, spec.entry_generation, spec.new_img,
                                                             keep_mask, spec.swap_epoch, spec.is_shrink});
                    if (spec.is_shrink)
                        ++stats_.rank_down_swaps;
                    else if (spec.src_img != nullptr)
                        ++stats_.rank_up_swaps;
                    spec.new_img = nullptr;
                }

                std::vector<CompletedUploadItem> completed_items;
                completed_items.reserve(storage_items.size() + buffer_items.size());
                auto mark_items = [&](const std::vector<UploadSnapshot>& items) {
                    for (const UploadSnapshot& item : items) {
                        if (item.written_mip_mask == 0)
                            continue;
                        if (item.img) {
                            Image::atomic_max_u64(item.img->streamed_detile_serial, s_detile);
                            if (item.meta && item.meta->layers > 1) {
                                if (item.img->streamed_slice_mip_mask.size() < item.meta->layers)
                                    item.img->streamed_slice_mip_mask.assign(item.meta->layers, 0u);
                                for (uint32_t l = item.first_layer;
                                     l < item.first_layer + item.layer_count && l < item.meta->layers; ++l)
                                    item.img->streamed_slice_mip_mask[l] |= item.written_mip_mask;
                                uint32_t all_l = ~0u;
                                for (uint32_t sm : item.img->streamed_slice_mip_mask)
                                    all_l &= sm;
                                item.img->streamed_resident_mip_mask |= all_l;
                            } else {
                                item.img->streamed_resident_mip_mask |= item.written_mip_mask;
                            }
                        }
                        if (auto lit = live_.find(item.texture_ptr); lit != live_.end() &&
                                                                     lit->second->generation == item.entry_generation &&
                                                                     lit->second->evict_epoch == item.evict_epoch) {
                            StreamedEntry& e = *lit->second;
                            uint32_t new_res = e.resident_mip_mask;
                            if (!e.per_slice_resident_mask.empty()) {
                                for (uint32_t l = item.first_layer; l < item.first_layer + item.layer_count; ++l) {
                                    e.per_slice_resident_mask[l] |= item.written_mip_mask;
                                    if (l < e.post_shrink_per_slice_written_mask.size())
                                        e.post_shrink_per_slice_written_mask[l] |= item.written_mip_mask;
                                }
                                uint32_t all_layers = ~0u;
                                for (uint32_t sm : e.per_slice_resident_mask)
                                    all_layers &= sm;
                                new_res |= all_layers;
                            } else {
                                new_res |= item.written_mip_mask;
                                e.post_shrink_written_mask |= item.written_mip_mask;
                            }
                            set_entry_resident_mask_locked(e, new_res);
                            e.upload_ready_serial = std::max(e.upload_ready_serial, s_detile);
                            e.last_upload_finished_ns = now_ns;
                            e.waiting_first_publish_sample = true;
                            record_entry_event_locked(e, "upl", item.written_mip_mask, e.resident_mip_mask);
                            completed_items.push_back(CompletedUploadItem{item.texture_ptr, item.entry_generation,
                                                                          item.written_mip_mask, item.first_layer,
                                                                          item.layer_count});
                        }
                    }
                };
                mark_items(storage_items);
                mark_items(buffer_items);

                ++stats_.upload_batches;
                if (batch_used_heap)
                    ++stats_.heap_detile_batches;
                if (batch_used_view)
                    ++stats_.view_detile_batches;
                stats_.detiled_subresources += batch_subresources;
                stats_.heap_detile_subresources += batch_heap_subresources;
                stats_.detiled_bytes += batch_detile_bytes;
                stats_.retained_mip_copies += batch_retained_copies;

                submit_detile_cb_locked(cmd, s_detile, heap_slice_id, std::move(detile_waits), std::move(batch_staging),
                                        std::move(batch_detile_bufs), std::move(batch_retained_images),
                                        std::move(image_swaps), std::move(completed_items));
                if (accepted_shrinks_in_batch > 0) {
                    inflight_recording_shrinks_ = (inflight_recording_shrinks_ > accepted_shrinks_in_batch)
                                                      ? (inflight_recording_shrinks_ - accepted_shrinks_in_batch)
                                                      : 0u;
                    if (inflight_recording_shrinks_ == 0)
                        reclaim_finish_cv_.notify_all();
                    wake_shrink = true;
                }
            }
        }
        if (!cancelled_shrinks.empty()) {
            std::lock_guard<std::mutex> lk(mu_);
            const bool had_tracked = !slot_syncs.empty() || !newly_retired.empty();
            for (const CancelledShrink& cs : cancelled_shrinks) {
                if (auto lit = live_.find(cs.texture_ptr);
                    lit != live_.end() && lit->second->generation == cs.entry_generation) {
                    StreamedEntry& e = *lit->second;
                    e.inflight_cancel_evict_mask = 0;
                    enqueue_slot_syncs_for_entry_locked(e, slot_syncs, /*count_as_swap=*/false);
                }
            }
            if (!had_tracked && !slot_syncs.empty())
                ++active_reclaim_finishes_;
        }
    }

    finish_reclaim_unlocked(destroy_images, release_refs, recycle_bufs, slot_syncs, newly_retired, freed_staging,
                            wake_shrink);
}

} // namespace host::gfx::textures
