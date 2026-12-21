#include "gfx/d3d12_pipelines_internal.h"

namespace host::gfx::pipeline_detail {

std::shared_ptr<GplCache::PrSlot>
get_or_init_deferred_pr_slot(XsDevice* dev, const GplCache::PrKey& prk, const std::string& identity,
                             const std::vector<GplCache::PrSlot::DeferredStage>& stages) {
    auto slot = dev->gpl_cache->pr.get_or_add(prk);
    std::call_once(slot->built, [&] {
        slot->store_key = store_key_pr(prk);
        slot->alias_key = pr_aliases(prk, dev->ctx->vrs()).active;
        slot->prk = prk;
        slot->identity = identity;
        slot->deferred_stages = stages;
        slot->deferred = true;
        if (PipelineBinaryStore* store = dev->ctx->binary_store()) {
            std::vector<uint8_t> sc_bytes;
            PrSidecar sc;
            if (store->lookup_alias_sidecar(slot->alias_key, sc_bytes) && decode_pr_sidecar(sc_bytes, sc) &&
                reinstall_literal_samplers(dev, sc.samplers)) {
                slot->in_cache.store(true, std::memory_order_release);
                slot->persisted = true;
            }
        }
        slot->deferred_cold = !slot->in_cache.load(std::memory_order_acquire);
    });
    return slot;
}

// Captured pruned PR libraries are prebuilt ahead of play by `--prebuild`. When a novel first-seen (VS, PS) pair
// requests a pruned PR that is cold in PipelineBinaryStore while its functionally identical unpruned PR is warm,
// callers link the warm generic PR immediately (keeping that linked pipeline on the current PipelineEntry) and submit
// this background Upgrade job to compile, persist, and record the pruned PR in gpl_used.bin for subsequent PSOs
// sharing that pruned PR key and future runs.
void enqueue_pruned_pr_upgrade(XsDevice* dev, std::shared_ptr<GplCache::PrSlot> pruned_pr) {
    if (!dev || !dev->gpl_cache || !pruned_pr || !pruned_pr->deferred ||
        pruned_pr->lib_ready.load(std::memory_order_acquire))
        return;
    GplCache& gpl = *dev->gpl_cache;
    if (gpl.stop_prewarm.load(std::memory_order_acquire))
        return;
    const PipelineJobKey pr_key{pruned_pr->store_key.lo, pruned_pr->store_key.hi, PipelineJobKind::GfxPrLib};
    const uint64_t tag = pruned_pr->prk.main_hash;
    std::string label = pruned_pr->identity;
    const PipelineSubmitResult res = gpl.scheduler.submit(
        pr_key, PipelineJobPriority::Upgrade,
        [dev, pruned_pr = std::move(pruned_pr)]() -> PipelineJobOutcome {
            if (dev->gpl_cache && dev->gpl_cache->stop_prewarm.load(std::memory_order_acquire))
                return PipelineJobOutcome::Done;
            ensure_pr_lib(dev, *pruned_pr);
            if (!pruned_pr->lib && !pruned_pr->refusal.empty() && dev->gpl_cache)
                dev->gpl_cache->scheduler.record_failure(PipelineJobKind::GfxPrLib, pruned_pr->prk.main_hash,
                                                         pruned_pr->identity, pruned_pr->refusal);
            if (pruned_pr->lib && pruned_pr->persisted)
                record_gpl_manifest_pr(dev, *pruned_pr);
            return PipelineJobOutcome::Done;
        },
        tag, std::move(label));
    if (res == PipelineSubmitResult::Enqueued)
        gpl.pruned_pr_bg_upgrades.fetch_add(1, std::memory_order_relaxed);
}

void ensure_pr_lib(XsDevice* dev, GplCache::PrSlot& slot) {
    if (!slot.deferred)
        return;
    std::call_once(slot.lib_once, [&] {
        // S4: keep deferred bytecode intact if this callback exits by exception so a call_once retry can succeed.
        struct ReleaseStages {
            GplCache::PrSlot& s;
            int uncaught = std::uncaught_exceptions();
            ~ReleaseStages() {
                if (std::uncaught_exceptions() == uncaught)
                    std::vector<GplCache::PrSlot::DeferredStage>().swap(s.deferred_stages);
            }
        } release_stages{slot};
        const auto t0 = std::chrono::steady_clock::now();
        PipelineBinaryStore* store = dev->ctx->binary_store();
        std::string fail_why;
        for (const auto& ds : slot.deferred_stages) {
            if (__builtin_expect(is_program_passed_over(ds.hash), 0)) {
                const ShaderProgramRef ref{ds.bytecode.data(), uint64_t(ds.bytecode.size()), ds.hash};
                slot.refusal = std::string("no translated GPU program for ") + program_identity(ds.name, ref) + ": " +
                               kPassOverRefusalMessage;
                return;
            }
        }
        if ((slot.prk.main_hash && __builtin_expect(is_program_passed_over(slot.prk.main_hash), 0)) ||
            (slot.prk.hs_hash && __builtin_expect(is_program_passed_over(slot.prk.hs_hash), 0)) ||
            (slot.prk.ds_hash && __builtin_expect(is_program_passed_over(slot.prk.ds_hash), 0)) ||
            (slot.prk.gs_hash && __builtin_expect(is_program_passed_over(slot.prk.gs_hash), 0))) {
            slot.refusal =
                std::string("no translated GPU program for ") + slot.identity + ": " + kPassOverRefusalMessage;
            return;
        }
        if (!slot.deferred_cold) {
            if (!store) {
                fail_why = "no pipeline binary store";
            } else {
                std::vector<uint8_t> sc_bytes;
                std::vector<PipelineBinaryBlob> blobs;
                PrSidecar sc;
                bool alias_present = false;
                if (!store->lookup_alias(slot.alias_key, sc_bytes, blobs, &alias_present)) {
                    fail_why =
                        alias_present ? "dangling or corrupt content record for alias" : "alias vanished from store";
                } else if (!decode_pr_sidecar(sc_bytes, sc)) {
                    fail_why = "sidecar decode failed";
                } else if (!reinstall_literal_samplers(dev, sc.samplers)) {
                    fail_why = "literal sampler index mismatch";
                } else {
                    guard_sw_bvh_fallback_under_elision(dev->ctx, sc.sw_bvh_fallback, slot.prk.main_hash,
                                                        sc.stages.empty() ? 0u : sc.stages[0].program_id, "PR");
                    GplPreRasterDesc rprd{};
                    rprd.polygon_mode = slot.prk.polygon_mode;
                    rprd.depth_clamp_enable = slot.prk.depth_clamp;
                    rprd.conservative_raster = slot.prk.conservative_raster;
                    rprd.patch_control_points = slot.prk.patch_control_points;
                    rprd.stage_count = uint32_t(sc.stages.size());
                    for (uint32_t i = 0; i < rprd.stage_count; ++i) {
                        rprd.stages[i] = {sc.stages[i].stage, nullptr, &sc.stages[i].specialisation,
                                          sc.stages[i].full_subgroups, sc.stages[i].required_subgroup_size};
                        rprd.stages[i].native_v1 = sc.stages[i].native_v1;
                    }
                    ScopedVkPipeline restored{dev->ctx->device(),
                                              dev->ctx->restore_gpl_pre_raster(rprd, blobs, fail_why)};
                    if (restored.handle) {
                        const uint64_t us = uint64_t(
                            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0)
                                .count());
                        for (const auto& st : sc.stages)
                            remember_fault_program(st.program_id, st.program_hash);
                        slot.root_key = sc.root_key;
                        slot.vs_inputs = std::move(sc.vs_inputs);
                        slot.declared_buffer_slots = std::move(sc.declared_buffer_slots);
                        slot.pgo_recipe = std::move(sc.pgo_recipe);
                        slot.rt_use.store(sc.rt_use, std::memory_order_release);
                        slot.lib = restored.release();
                        slot.lib_ready.store(true, std::memory_order_release);
                        ++dev->gpl_cache->pr_built;
                        ++dev->gpl_cache->binary_hits;
                        dev->gpl_cache->frame_restores.fetch_add(1, std::memory_order_relaxed);
                        dev->gpl_cache->frame_restore_us.fetch_add(us, std::memory_order_relaxed);
                        dev->gpl_cache->total_restore_us.fetch_add(us, std::memory_order_relaxed);
                        return;
                    }
                }
            }
            ++dev->gpl_cache->lazy_store_misses;
            record_restore_failure(dev, "GPL PR", slot.identity, fail_why);
        }
        slot.persisted = false;
        // P3: fall back to translating, compiling, and replacing the corrupt/rejected store entry instead of stopping.
        if (slot.deferred_stages.empty()) {
            slot.refusal = "lazy GPL PR restore failed: " + fail_why;
            return;
        }
        std::vector<RecordedLiteralSampler> recorded_samplers;
        TranslationContext tc = make_translation_context(dev, store ? &recorded_samplers : nullptr);
        ProgramTranslation t[4];
        GplPreRasterDesc prd{};
        prd.polygon_mode = slot.prk.polygon_mode;
        prd.depth_clamp_enable = slot.prk.depth_clamp;
        prd.conservative_raster = slot.prk.conservative_raster;
        prd.patch_control_points = slot.prk.patch_control_points;
        PrSidecar sc_out{};
        PipelineRtUse pr_rt_use = PipelineRtUse::NoRt;
        const size_t nstages = std::min<size_t>(slot.deferred_stages.size(), 4);
        for (size_t i = 0; i < nstages; ++i) {
            const auto& ds = slot.deferred_stages[i];
            const ShaderProgramRef ref{ds.bytecode.data(), uint64_t(ds.bytecode.size()), ds.hash};
            configure_stage_translation(tc, ds.stage, slot.prk.vertex_payload, slot.prk.rect_list,
                                        slot.prk.prune_outputs ? &slot.prk.live_outputs : nullptr);
            if (!find_translation(ref.hash_fnv1a, ref.guest_ptr, ref.size_bytes, tc, t[i])) {
                slot.refusal = std::string("no translated GPU program for ") + program_identity(ds.name, ref) +
                               (t[i].refusal.empty() ? "" : ": " + t[i].refusal);
                return;
            }
            if (t[i].stage != ds.stage) {
                slot.refusal = std::string("the translation of the ") + ds.name + " is of another stage";
                return;
            }
            if (t[i].needs_uniform_control_flow && !dev->ctx->supports_uniform_control_flow()) {
                slot.refusal = std::string("the translation of the ") + ds.name +
                               " needs VK_KHR_shader_subgroup_uniform_control_flow, which this device lacks";
                return;
            }
            if (t[i].needs_image_int64_atomics && !dev->ctx->supports_image_int64_atomics()) {
                slot.refusal = std::string("the translation of the ") + ds.name +
                               " needs 64-bit image atomics (shaderImageInt64Atomics), which this device lacks";
                return;
            }
            if (t[i].launch != LaunchLayout::RootRegisters) {
                slot.refusal = std::string("the translation of the ") + ds.name +
                               " reads a root table (only the builder's compute programs do)";
                return;
            }
            if (ds.stage == ProgramStage::Mesh)
                if (const std::string why = mesh_limits_refusal(t[i], dev->ctx->mesh_limits()); !why.empty()) {
                    slot.refusal = why;
                    return;
                }
            const bool full_sg = ds.stage == ProgramStage::Mesh && t[i].full_subgroups;
            const uint32_t req_sg = graphics_required_subgroup(ds.stage, t[i]);
            prd.stages[prd.stage_count++] = {ds.vk,   &t[i].spirv, &t[i].specialisation,
                                             full_sg, req_sg,      t[i].native_abi};
            sc_out.stages.push_back({ds.vk, full_sg, req_sg, t[i].program_id, ref.hash_fnv1a, t[i].specialisation});
            sc_out.stages.back().native_v1 = t[i].native_abi;
            guard_sw_bvh_fallback_under_elision(dev->ctx, t[i].sw_bvh_fallback, ref.hash_fnv1a, t[i].program_id, "PR");
            sc_out.sw_bvh_fallback |= t[i].sw_bvh_fallback;
            merge_declared_buffer_slots(sc_out.declared_buffer_slots, t[i].declared_buffer_slots);
            pr_rt_use = combine_pipeline_rt_use(pr_rt_use, spirv_uses_ray_query(t[i].spirv));
            if (tc.rect_list_stage) {
                if (slot.prk.gs_size || slot.prk.hs_size) {
                    slot.refusal = "a rect list with its own geometry or tessellation stage";
                    return;
                }
                if (t[i].rect_stage.empty()) {
                    slot.refusal = "topology type 0x13 (rect list), and the vertex program's translation did not hand "
                                   "back its rect-list stage";
                    return;
                }
                prd.stages[prd.stage_count++] = {
                    VK_SHADER_STAGE_GEOMETRY_BIT, &t[i].rect_stage, nullptr, false, 0, t[i].native_abi};
                sc_out.stages.push_back({VK_SHADER_STAGE_GEOMETRY_BIT, false, 0, 0, 0, {}});
                sc_out.stages.back().native_v1 = t[i].native_abi;
                pr_rt_use = combine_pipeline_rt_use(pr_rt_use, spirv_uses_ray_query(t[i].rect_stage));
            }
        }
        const StoreKey pr_ckey =
            store ? content_key_pr(slot.prk, prd, t[0].root_key, t[0].inputs, recorded_samplers, dev->ctx->vrs())
                  : StoreKey{};
        std::optional<ContentBuild> build;
        bool replace = !slot.deferred_cold;
        if (slot.deferred_cold && store) {
            build.emplace(*dev->gpl_cache, pr_ckey);
            std::vector<uint8_t> sc_bytes;
            std::vector<PipelineBinaryBlob> blobs;
            PrSidecar sc;
            if (store->lookup(pr_ckey, sc_bytes, blobs) && decode_pr_sidecar(sc_bytes, sc) &&
                reinstall_literal_samplers(dev, sc.samplers)) {
                GplPreRasterDesc rprd{};
                rprd.polygon_mode = slot.prk.polygon_mode;
                rprd.depth_clamp_enable = slot.prk.depth_clamp;
                rprd.conservative_raster = slot.prk.conservative_raster;
                rprd.patch_control_points = slot.prk.patch_control_points;
                rprd.stage_count = uint32_t(sc.stages.size());
                for (uint32_t i = 0; i < rprd.stage_count; ++i) {
                    rprd.stages[i] = {sc.stages[i].stage, nullptr, &sc.stages[i].specialisation,
                                      sc.stages[i].full_subgroups, sc.stages[i].required_subgroup_size};
                    rprd.stages[i].native_v1 = sc.stages[i].native_v1;
                }
                ScopedVkPipeline restored{dev->ctx->device(), dev->ctx->restore_gpl_pre_raster(rprd, blobs, fail_why)};
                if (restored.handle) {
                    for (const auto& st : sc_out.stages)
                        remember_fault_program(st.program_id, st.program_hash);
                    slot.persisted = pr_aliases(slot.prk, dev->ctx->vrs()).put(*store, pr_ckey);
                    slot.root_key = t[0].root_key;
                    slot.vs_inputs = std::move(t[0].inputs);
                    slot.declared_buffer_slots = std::move(sc_out.declared_buffer_slots);
                    slot.rt_use.store(pr_rt_use, std::memory_order_release);
                    slot.lib = restored.release();
                    slot.lib_ready.store(true, std::memory_order_release);
                    ++dev->gpl_cache->pr_built;
                    ++dev->gpl_cache->binary_hits;
                    return;
                }
            }
            if (store->contains(pr_ckey)) {
                replace = true;
                record_restore_failure(dev, "GPL PR", slot.identity,
                                       fail_why.empty() ? "invalid content record or literal sampler indices"
                                                        : fail_why);
            }
        }
        std::string cwhy;
        std::vector<PipelineBinaryBlob> captured;
        ScopedVkPipeline compiled{dev->ctx->device(),
                                  dev->ctx->create_gpl_pre_raster(prd, cwhy, dev->vk_cache, nullptr, slot.identity,
                                                                  store ? &captured : nullptr)};
        if (!compiled.handle) {
            slot.refusal = cwhy;
            return;
        }
        for (const auto& st : sc_out.stages)
            remember_fault_program(st.program_id, st.program_hash);
        if (store) {
            if (!captured.empty()) {
                sc_out.root_key = t[0].root_key;
                sc_out.vs_inputs = t[0].inputs;
                sc_out.samplers = std::move(recorded_samplers);
                sc_out.rt_use = pr_rt_use;
                SidecarWriter sw;
                encode_pr_sidecar(sc_out, sw);
                if (store->put(pr_ckey, sw.data(), sw.size(), captured, replace))
                    slot.persisted = pr_aliases(slot.prk, dev->ctx->vrs()).put(*store, pr_ckey);
            }
            ++dev->gpl_cache->binary_misses;
            if (slot.persisted && dev->gpl_cache->boot_drain_done.load(std::memory_order_acquire))
                record_gpl_manifest_pr(dev, slot);
        } else {
            save_pipeline_cache_now_and_then(dev);
        }
        const uint64_t us = uint64_t(
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
        dev->gpl_cache->frame_restores.fetch_add(1, std::memory_order_relaxed);
        dev->gpl_cache->frame_restore_us.fetch_add(us, std::memory_order_relaxed);
        dev->gpl_cache->total_restore_us.fetch_add(us, std::memory_order_relaxed);
        // S3 + S4: publish validated/rebuilt metadata and VkPipeline only after all throwing steps complete.
        slot.root_key = t[0].root_key;
        slot.vs_inputs = std::move(t[0].inputs);
        slot.declared_buffer_slots = std::move(sc_out.declared_buffer_slots);
        slot.rt_use.store(pr_rt_use, std::memory_order_release);
        slot.lib = compiled.release();
        slot.lib_ready.store(true, std::memory_order_release);
        ++dev->gpl_cache->pr_built;
    });
}

void ensure_fs_lib(XsDevice* dev, GplCache::FsSlot& slot) {
    if (!slot.deferred)
        return;
    std::call_once(slot.lib_once, [&] {
        const ShaderProgramRef ref{slot.ps_bytes ? slot.ps_bytes->data() : nullptr, slot.fsk.ps_size, slot.fsk.ps_hash};
        const auto t0 = std::chrono::steady_clock::now();
        PipelineBinaryStore* store = dev->ctx->binary_store();
        std::string fail_why;
        if (slot.fsk.has_ps && __builtin_expect(is_program_passed_over(slot.fsk.ps_hash), 0)) {
            slot.refusal = std::string("no translated GPU program for ") + program_identity("PS", ref) + ": " +
                           kPassOverRefusalMessage;
            return;
        }
        if (!slot.deferred_cold) {
            if (!store) {
                fail_why = "no pipeline binary store";
            } else {
                std::vector<uint8_t> sc_bytes;
                std::vector<PipelineBinaryBlob> blobs;
                FsSidecar sc;
                bool alias_present = false;
                if (!store->lookup_alias(slot.alias_key, sc_bytes, blobs, &alias_present)) {
                    fail_why =
                        alias_present ? "dangling or corrupt content record for alias" : "alias vanished from store";
                } else if (!decode_fs_sidecar(sc_bytes, sc)) {
                    fail_why = "sidecar decode failed";
                } else if (!reinstall_literal_samplers(dev, sc.samplers)) {
                    fail_why = "literal sampler index mismatch";
                } else {
                    guard_sw_bvh_fallback_under_elision(dev->ctx, sc.sw_bvh_fallback, slot.fsk.ps_hash, sc.program_id,
                                                        "PS");
                    GplFragmentShaderDesc fsd{};
                    fsd.has_stage = slot.fsk.has_ps;
                    fsd.samples = slot.fsk.samples;
                    fsd.sample_shading = slot.fsk.sample_shading;
                    fsd.min_sample_shading = slot.min_sample_shading;
                    fsd.stage = {VK_SHADER_STAGE_FRAGMENT_BIT, nullptr, &sc.specialisation, false, 0};
                    fsd.stage.native_v1 = sc.native_abi;
                    ScopedVkPipeline restored{dev->ctx->device(),
                                              dev->ctx->restore_gpl_fragment_shader(fsd, blobs, fail_why)};
                    if (restored.handle) {
                        const uint64_t us = uint64_t(
                            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0)
                                .count());
                        slot.declared_buffer_slots = std::move(sc.declared_buffer_slots);
                        slot.publish_recipe(std::move(sc.pgo_recipe), sc.has_pgo_section);
                        if (sc.has_input_words)
                            slot.publish_input_words(sc.input_words);
                        slot.rt_use.store(sc.rt_use, std::memory_order_release);
                        slot.lib = restored.release();
                        slot.lib_ready.store(true, std::memory_order_release);
                        ++dev->gpl_cache->fs_built;
                        ++dev->gpl_cache->binary_hits;
                        dev->gpl_cache->frame_restores.fetch_add(1, std::memory_order_relaxed);
                        dev->gpl_cache->frame_restore_us.fetch_add(us, std::memory_order_relaxed);
                        dev->gpl_cache->total_restore_us.fetch_add(us, std::memory_order_relaxed);
                        return;
                    }
                }
            }
            ++dev->gpl_cache->lazy_store_misses;
            record_restore_failure(dev, "GPL FS", slot.identity, fail_why);
        }
        slot.persisted = false;
        // P3: fall back to translating, compiling, and replacing the corrupt/rejected store entry instead of stopping.
        if (slot.fsk.has_ps && !ref.present()) {
            slot.refusal = "lazy GPL FS restore failed: " + fail_why;
            return;
        }
        GplFragmentShaderDesc fsd{};
        fsd.has_stage = slot.fsk.has_ps;
        fsd.samples = slot.fsk.samples;
        fsd.sample_shading = slot.fsk.sample_shading;
        fsd.min_sample_shading = slot.min_sample_shading;
        std::vector<RecordedLiteralSampler> recorded_samplers;
        ProgramTranslation tps;
        if (slot.fsk.has_ps) {
            TranslationContext tc = make_translation_context(dev, store ? &recorded_samplers : nullptr);
            tc.stage = ProgramStage::Pixel;
            tc.dual_src_blend = slot.fsk.dual_src_blend;
            tc.full_precision_rt_mask = slot.fsk.full_precision_rt_mask;
            if (!find_translation(ref.hash_fnv1a, ref.guest_ptr, ref.size_bytes, tc, tps)) {
                slot.refusal = std::string("no translated GPU program for ") + program_identity("PS", ref) +
                               (tps.refusal.empty() ? "" : ": " + tps.refusal);
                return;
            }
            if (tps.stage != ProgramStage::Pixel) {
                slot.refusal = "the translation of the PS is of another stage";
                return;
            }
            if (tps.needs_uniform_control_flow && !dev->ctx->supports_uniform_control_flow()) {
                slot.refusal =
                    "the translation of the PS needs VK_KHR_shader_subgroup_uniform_control_flow, which this device "
                    "lacks";
                return;
            }
            if (tps.needs_image_int64_atomics && !dev->ctx->supports_image_int64_atomics()) {
                slot.refusal =
                    "the translation of the PS needs 64-bit image atomics (shaderImageInt64Atomics), which this device "
                    "lacks";
                return;
            }
            if (tps.launch != LaunchLayout::RootRegisters) {
                slot.refusal = "the translation of the PS reads a root table (only the builder's compute programs do)";
                return;
            }
            guard_sw_bvh_fallback_under_elision(dev->ctx, tps.sw_bvh_fallback, slot.fsk.ps_hash, tps.program_id, "PS");
            fsd.stage = {VK_SHADER_STAGE_FRAGMENT_BIT, &tps.spirv, &tps.specialisation, false,
                         graphics_required_subgroup(ProgramStage::Pixel, tps)};
            fsd.stage.native_v1 = tps.native_abi;
        }
        const PipelineRtUse fs_rt_use = slot.fsk.has_ps ? spirv_uses_ray_query(tps.spirv) : PipelineRtUse::NoRt;
        const StoreKey fs_ckey =
            store && slot.fsk.has_ps ? content_key_fs(slot.fsk, tps, recorded_samplers, dev->ctx->vrs()) : StoreKey{};
        std::optional<ContentBuild> build;
        bool replace = !slot.deferred_cold;
        if (slot.deferred_cold && store && slot.fsk.has_ps) {
            build.emplace(*dev->gpl_cache, fs_ckey);
            std::vector<uint8_t> sc_bytes;
            std::vector<PipelineBinaryBlob> blobs;
            FsSidecar sc;
            if (store->lookup(fs_ckey, sc_bytes, blobs) && decode_fs_sidecar(sc_bytes, sc) &&
                reinstall_literal_samplers(dev, sc.samplers)) {
                GplFragmentShaderDesc rfsd = fsd;
                rfsd.stage = {VK_SHADER_STAGE_FRAGMENT_BIT, nullptr, &sc.specialisation, false, 0};
                rfsd.stage.native_v1 = sc.native_abi;
                ScopedVkPipeline restored{dev->ctx->device(),
                                          dev->ctx->restore_gpl_fragment_shader(rfsd, blobs, fail_why)};
                if (restored.handle) {
                    remember_fault_program(tps.program_id, slot.fsk.ps_hash);
                    PgoStageRecipe ps_recipe = recipe_from_translation(tps);
                    if (pgo_specialize_enabled() && !sc.has_pgo_section)
                        (void)upgrade_fs_sidecar_pgo(*store, fs_ckey, sc, ps_recipe, blobs);
                    upgrade_fs_sidecar_input_words(dev, fs_ckey, sc, tps);
                    slot.publish_from_translation(slot.fsk.ps_hash, tps);
                    slot.persisted = fs_aliases(slot.fsk, dev->ctx->vrs()).put(*store, fs_ckey);
                    slot.declared_buffer_slots = std::move(tps.declared_buffer_slots);
                    slot.publish_recipe(std::move(ps_recipe), true);
                    slot.rt_use.store(fs_rt_use, std::memory_order_release);
                    slot.lib = restored.release();
                    slot.lib_ready.store(true, std::memory_order_release);
                    ++dev->gpl_cache->fs_built;
                    ++dev->gpl_cache->binary_hits;
                    return;
                }
            }
            if (store->contains(fs_ckey)) {
                replace = true;
                record_restore_failure(dev, "GPL FS", slot.identity,
                                       fail_why.empty() ? "invalid content record or literal sampler indices"
                                                        : fail_why);
            }
        }
        std::string cwhy;
        std::vector<PipelineBinaryBlob> captured;
        ScopedVkPipeline compiled{dev->ctx->device(),
                                  dev->ctx->create_gpl_fragment_shader(fsd, cwhy, dev->vk_cache, nullptr, slot.identity,
                                                                       store ? &captured : nullptr)};
        if (!compiled.handle) {
            slot.refusal = cwhy;
            return;
        }
        if (slot.fsk.has_ps)
            remember_fault_program(tps.program_id, slot.fsk.ps_hash);
        if (store && slot.fsk.has_ps) {
            if (!captured.empty()) {
                const bool pgo_on = pgo_specialize_enabled();
                const FsSidecar sc_out =
                    fs_sidecar_of(tps, std::move(recorded_samplers),
                                  pgo_on ? recipe_from_translation(tps) : PgoStageRecipe{}, {}, fs_rt_use, pgo_on);
                SidecarWriter sw;
                encode_fs_sidecar(sc_out, sw);
                if (store->put(fs_ckey, sw.data(), sw.size(), captured, replace))
                    slot.persisted = fs_aliases(slot.fsk, dev->ctx->vrs()).put(*store, fs_ckey);
            }
            ++dev->gpl_cache->binary_misses;
            if (slot.persisted && dev->gpl_cache->boot_drain_done.load(std::memory_order_acquire))
                record_gpl_manifest_fs(dev, slot);
        } else if (!store && slot.fsk.has_ps) {
            save_pipeline_cache_now_and_then(dev);
        }
        const uint64_t us = uint64_t(
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
        dev->gpl_cache->frame_restores.fetch_add(1, std::memory_order_relaxed);
        dev->gpl_cache->frame_restore_us.fetch_add(us, std::memory_order_relaxed);
        dev->gpl_cache->total_restore_us.fetch_add(us, std::memory_order_relaxed);
        slot.declared_buffer_slots = std::move(tps.declared_buffer_slots);
        slot.publish_recipe(recipe_from_translation(tps), true);
        slot.publish_from_translation(slot.fsk.ps_hash, tps);
        slot.rt_use.store(fs_rt_use, std::memory_order_release);
        slot.lib = compiled.release();
        slot.lib_ready.store(true, std::memory_order_release);
        ++dev->gpl_cache->fs_built;
    });
}

VkPipeline build_or_get_vi_lib(XsDevice* dev, VkPrimitiveTopology topology,
                               const std::vector<VertexInputElementDesc>& input_elements,
                               const std::vector<StageElement>& vs_inputs, uint32_t& out_bindings, std::string& why) {
    GplCache::ViKey vik{};
    vik.topology = topology;
    vertex_input_for(input_elements, vs_inputs, vik.bindings, vik.attributes, out_bindings, why);
    if (!why.empty())
        return VK_NULL_HANDLE;
    auto vi_slot = dev->gpl_cache->vi.get_or_add(vik);
    std::call_once(vi_slot->built, [&] {
        GplVertexInputDesc vid{vik.topology, vik.bindings, vik.attributes};
        std::string vwhy;
        vi_slot->lib = dev->ctx->create_gpl_vertex_input(vid, vwhy);
        if (!vi_slot->lib) {
            vi_slot->refusal = vwhy;
            return;
        }
        ++dev->gpl_cache->vi_built;
    });
    if (!vi_slot->lib) {
        why = vi_slot->refusal;
        return VK_NULL_HANDLE;
    }
    return vi_slot->lib;
}

void materialize_graphics(XsDevice* dev, PipelineEntry& entry) {
    if (entry.ready.load(std::memory_order_acquire) || !entry.gfx_deferred)
        return;
    const GuestThread::WaitScope note("building a graphics pipeline or waiting for it (the object is its PS)",
                                      entry.stage_hash[1], diag::tl::Bucket::compile);
    std::call_once(entry.gfx_link_once, [&] {
        if (entry.ready.load(std::memory_order_acquire))
            return;
        const bool track_stutter = dev && dev->ctx && dev->ctx->stutter_log_active();
        const auto t_gfx0 = track_stutter ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        // S4: retain deferred_gfx until this callback finishes normally so a retry after an exception still sees it.
        struct ReleaseDeferredLink {
            std::shared_ptr<DeferredGplLink>& ref;
            int uncaught = std::uncaught_exceptions();
            ~ReleaseDeferredLink() {
                if (std::uncaught_exceptions() == uncaught)
                    ref.reset();
            }
        } release_link{entry.deferred_gfx};
        const auto& link = entry.deferred_gfx;
        if (link && link->mono) {
            if (!link->mono_desc) {
                entry.refusal = "graphics pipeline (device slot 86) for " + entry.identity +
                                ": missing deferred monolithic graphics description";
                entry.ready.store(true, std::memory_order_release);
                return;
            }
            const auto t_m0 = std::chrono::steady_clock::now();
            GraphicsBuildTiming timing{};
            const MonoGraphicsOutcome res = build_or_restore_mono_graphics(
                dev, entry, link->mono_desc->desc, link->mono_desc_hash, link->mono_root_key, entry.mesh,
                link->mono_rect, link->vi_topology, link->mono_compile_name, /*is_deferred=*/true, timing);
            const uint64_t us = uint64_t(
                std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t_m0).count());
            if (res.ok && dev->gpl_cache) {
                dev->gpl_cache->frame_restores.fetch_add(1, std::memory_order_relaxed);
                dev->gpl_cache->frame_restore_us.fetch_add(us, std::memory_order_relaxed);
                dev->gpl_cache->total_restore_us.fetch_add(us, std::memory_order_relaxed);
            }
            if (res.ok && link->post_boot_miss_pending) {
                GraphicsBuildMissInfo m{};
                m.newly_built = true;
                m.non_gpl_compile = !res.restored;
                m.pr_lazy_restore = res.restored;
                record_post_boot_graphics_pso_miss(dev, entry, link->post_boot_desc_hash, link->post_boot_root_key,
                                                   link->post_boot_captured, entry.compile_at_create, entry.create_rip,
                                                   m);
            }
            entry.ready.store(true, std::memory_order_release);
            if (res.ok && __builtin_expect(track_stutter, 0)) {
                const uint64_t dur_ns = uint64_t(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t_gfx0)
                        .count());
                if (dur_ns >= dev->ctx->stutter_threshold_ns()) {
                    char detail[256];
                    std::snprintf(detail, sizeof detail,
                                  "stage=graphics_mono restored=%d total_us=%llu hash=0x%016llx id=%.140s",
                                  int(res.restored), static_cast<unsigned long long>(us),
                                  static_cast<unsigned long long>(entry.program_hash), entry.identity.c_str());
                    dev->ctx->log_stutter_event("PIPELINE", dur_ns, detail);
                }
            }
            return;
        }
        if (!link || !link->pr_slot || !link->fs_slot) {
            entry.refusal =
                "graphics pipeline (device slot 86) for " + entry.identity + ": missing deferred link state";
            entry.ready.store(true, std::memory_order_release);
            return;
        }
        // Build/restore the fragment library before retry_prune_on_materialize so pixel_input_words() hits
        // link->fs_slot->input_words in O(1) without translating the pixel shader a second time.
        ensure_fs_lib(dev, *link->fs_slot);
        if (!link->fs_slot->lib) {
            entry.refusal = "graphics pipeline (device slot 86) for " + entry.identity + ": " + link->fs_slot->refusal;
            entry.ready.store(true, std::memory_order_release);
            return;
        }
        std::shared_ptr<GplCache::PrSlot> pr_slot = link->pr_slot;
        const DiagConfig& diag = runtime_config().vk.diag;
        const bool stage_overridden =
            diag.shader_override &&
            ((link->fs_slot->fsk.has_ps && diag.shader_is_overridden(link->fs_slot->fsk.ps_hash)) ||
             (pr_slot->prk.main_hash != 0 && diag.shader_is_overridden(pr_slot->prk.main_hash)));
        const bool want_upgrade = link->upgrade_prk.prune_outputs;
        const bool want_retry = link->retry_prune_on_materialize && !stage_overridden && !pr_slot->prk.prune_outputs &&
                                link->fs_slot->fsk.has_ps && link->fs_slot->ps_bytes &&
                                !link->fs_slot->ps_bytes->empty();
        if (want_upgrade || want_retry) {
            GplCache::PrKey pruned_prk{};
            bool have_pruned_key = false;
            if (want_upgrade) {
                pruned_prk = link->upgrade_prk;
                have_pruned_key = true;
            } else {
                ShaderProgramRef ps_ref{};
                ps_ref.hash_fnv1a = link->fs_slot->fsk.ps_hash;
                ps_ref.guest_ptr = link->fs_slot->ps_bytes->data();
                ps_ref.size_bytes = link->fs_slot->ps_bytes->size();
                InterfaceWords live;
                if (pixel_input_words(dev, link->fs_slot->fsk, ps_ref, live, /*allow_translate=*/true)) {
                    pruned_prk = pr_slot->prk;
                    pruned_prk.prune_outputs = true;
                    pruned_prk.live_outputs = live;
                    have_pruned_key = true;
                }
            }
            if (have_pruned_key) {
                auto pruned_pr =
                    get_or_init_deferred_pr_slot(dev, pruned_prk, pr_slot->identity, link->retry_pr_stages);
                const bool pruned_warm = pruned_pr->lib_ready.load(std::memory_order_acquire) ||
                                         pruned_pr->in_cache.load(std::memory_order_acquire);
                const bool generic_warm = pr_slot->lib_ready.load(std::memory_order_acquire) ||
                                          pr_slot->in_cache.load(std::memory_order_acquire);
                if (pruned_warm || !generic_warm) {
                    pr_slot = std::move(pruned_pr);
                    entry.pr_bound_flag = &pr_slot->bound;
                    entry.pr_slot_ref = pr_slot.get();
                    if (entry.quad_mask_info) {
                        entry.quad_mask_info->pr_slot = pr_slot;
                        entry.quad_mask_info->base_prk = pruned_prk;
                    }
                } else {
                    // Pruned PR is cold while the functionally identical unpruned PR is warm in PipelineBinaryStore:
                    // keep the warm unpruned PR on this PipelineEntry (0 ms stall) and build+record pruned
                    // asynchronously at Upgrade priority for subsequent PSOs sharing this PR key and future runs.
                    enqueue_pruned_pr_upgrade(dev, std::move(pruned_pr));
                }
            }
        }
        ensure_pr_lib(dev, *pr_slot);
        if (!pr_slot->lib) {
            entry.refusal = "graphics pipeline (device slot 86) for " + entry.identity + ": " + pr_slot->refusal;
            entry.ready.store(true, std::memory_order_release);
            return;
        }
        // S3: publish root_key and build VI from validated/rebuilt PR metadata after ensure_pr_lib completes.
        entry.root_key = pr_slot->root_key;
        VkPipeline vi_lib = link->vi_lib;
        if (!entry.mesh && !vi_lib) {
            std::string vwhy;
            vi_lib = build_or_get_vi_lib(dev, link->vi_topology, link->input_elements, pr_slot->vs_inputs,
                                         entry.vertex_bindings, vwhy);
            if (!vi_lib) {
                entry.refusal = "graphics pipeline (device slot 86) for " + entry.identity + ": " + vwhy;
                entry.ready.store(true, std::memory_order_release);
                return;
            }
        }
        VkPipeline libs[4];
        uint32_t lib_count = 0;
        if (!entry.mesh)
            libs[lib_count++] = vi_lib;
        libs[lib_count++] = pr_slot->lib;
        libs[lib_count++] = link->fs_slot->lib;
        libs[lib_count++] = link->fo_lib;
        std::string lwhy;
        const auto t_l0 = std::chrono::steady_clock::now();
        ScopedVkPipeline pipe{dev->ctx->device(), dev->ctx->link_gpl_pipeline(libs, lib_count, lwhy)};
        const uint64_t link_us = uint64_t(
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t_l0).count());
        dev->gpl_cache->frame_restore_us.fetch_add(link_us, std::memory_order_relaxed);
        dev->gpl_cache->total_restore_us.fetch_add(link_us, std::memory_order_relaxed);
        if (!pipe.handle) {
            entry.refusal = "graphics pipeline (device slot 86) for " + entry.identity + ": " + lwhy;
            entry.ready.store(true, std::memory_order_release);
            return;
        }
        {
            std::vector<DeclaredBufferSlot> merged = pr_slot->declared_buffer_slots;
            merge_declared_buffer_slots(merged, link->fs_slot->declared_buffer_slots);
            if (!merged.empty())
                dev->ctx->set_pipeline_native_buffer_slots(&entry, merged);
        }
        // The PGO record links its variants against the library this pipeline linked: a first-draw retry may have
        // replaced the deferred generic library (never built) with the pruned one.
        if (__builtin_expect(pgo_specialize_enabled(), 0))
            pgo_update_graphics_gpl_pso(dev, &entry, vi_lib, pr_slot, link->fs_slot->pgo_recipe,
                                        link->fs_slot->pgo_known);
        entry.rt_use.store(combine_pipeline_rt_use(pr_slot->rt_use.load(std::memory_order_acquire),
                                                   link->fs_slot->rt_use.load(std::memory_order_acquire)),
                           std::memory_order_release);
        entry.pipeline = pipe.release();
        ++dev->pipelines_built;
        ++dev->gpl_cache->fast_links;
        entry.prebuild_ok =
            !dev->ctx->binary_store() || (pr_slot->persisted && (!entry.has_ps || link->fs_slot->persisted));
        if (link->post_boot_miss_pending) {
            record_gpl_manifest_pr(dev, *pr_slot);
            if (entry.has_ps)
                record_gpl_manifest_fs(dev, *link->fs_slot);
            GraphicsBuildMissInfo m{};
            m.newly_built = true;
            m.pr_cold_compile = link->post_boot_pr_cold;
            m.fs_cold_compile = link->post_boot_fs_cold;
            m.pr_lazy_restore = link->post_boot_pr_lazy;
            m.fs_lazy_restore = link->post_boot_fs_lazy;
            m.sync_link = link->post_boot_sync_link;
            record_post_boot_graphics_pso_miss(dev, entry, link->post_boot_desc_hash, link->post_boot_root_key,
                                               link->post_boot_captured, entry.compile_at_create, entry.create_rip, m);
        }
        entry.ready.store(true, std::memory_order_release);
        if (__builtin_expect(track_stutter, 0)) {
            const uint64_t dur_ns =
                uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t_gfx0)
                             .count());
            if (dur_ns >= dev->ctx->stutter_threshold_ns()) {
                char detail[256];
                std::snprintf(detail, sizeof detail, "stage=graphics link_us=%llu hash=0x%016llx id=%.160s",
                              static_cast<unsigned long long>(link_us),
                              static_cast<unsigned long long>(entry.program_hash), entry.identity.c_str());
                dev->ctx->log_stutter_event("PIPELINE", dur_ns, detail);
            }
        }
    });
}

} // namespace host::gfx::pipeline_detail
