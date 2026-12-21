#include "gfx/vk_census.h"
#include "gfx/d3d12_pipelines_internal.h"

namespace host::gfx::pipeline_detail {

namespace {

bool pr_key_warm_in_store(XsDevice* dev, const GplCache::PrKey& prk) {
    if (!dev || !dev->ctx || !dev->gpl_cache)
        return false;
    if (auto existing = dev->gpl_cache->pr.find(prk);
        existing &&
        (existing->lib_ready.load(std::memory_order_acquire) || existing->in_cache.load(std::memory_order_acquire)))
        return true;
    PipelineBinaryStore* store = dev->ctx->binary_store();
    if (!store)
        return false;
    const StoreKey akey = pr_aliases(prk, dev->ctx->vrs()).active;
    if (!store->contains_alias(akey))
        return false;
    std::vector<uint8_t> sc_bytes;
    PrSidecar sc;
    return store->lookup_alias_sidecar(akey, sc_bytes) && decode_pr_sidecar(sc_bytes, sc) &&
           reinstall_literal_samplers(dev, sc.samplers);
}

} // namespace

void build_graphics_gpl(XsDevice* dev, const std::shared_ptr<PipelineEntry>& entry, const GraphicsPipelineDesc& desc,
                        uint64_t rip, bool record, std::string_view compile_name, bool allow_prune, bool mesh,
                        bool rect, GraphicsBuildTiming& timing, GraphicsBuildMissInfo* out_miss) {
    auto refuse = [&](const std::string& why) {
        entry->refusal = "graphics pipeline (device slot 86) for " + entry->identity + ": " + why;
    };
    // Phase B (areas/design/pipeline-miss.md): build/deduplicate 4-part (VS) or 3-part (Mesh) GPL libraries
    // per stage and fast-link the final pipeline in sub-microseconds.
    GplCache& gpl = *dev->gpl_cache;
    const census::GfxScope census_scope(desc.ms.hash_fnv1a, desc.vs.hash_fnv1a, desc.ps.hash_fnv1a); // gate 69
    const bool async_cold = false;
    const std::string_view cname = compile_name.empty() ? std::string_view(entry->identity) : compile_name;

    // 1. Fragment shader library (PS or stageCount=0 depth-only) FIRST so a cold build translates the pixel shader
    //    once and publishes its input_words before dead-export pruning computes PrKey (avoiding translating the PS
    //    a second time in link_live_outputs).
    const GplCache::FsKey fsk = make_fs_key(desc);
    auto fs_slot = gpl.fs.get_or_add(fsk);
    bool fs_compiled = false;
    bool fs_compiled_now = false;
    bool fs_restored_now = false;
    std::call_once(fs_slot->built, [&] {
        PipelineBinaryStore* store = fsk.has_ps ? dev->ctx->binary_store() : nullptr;
        const StoreKey fs_skey = fsk.has_ps ? store_key_fs(fsk) : StoreKey{};
        const auto fs_keys = fs_aliases(fsk, dev->ctx->vrs());
        const StoreKey fs_akey = fs_keys.active;
        fs_slot->store_key = fs_skey;
        fs_slot->alias_key = fs_akey;
        fs_slot->fsk = fsk;
        fs_slot->min_sample_shading = desc.vk_multisample_state.minSampleShading;
        if (fsk.has_ps && __builtin_expect(is_program_passed_over(desc.ps.hash_fnv1a), 0)) {
            fs_slot->refusal = std::string("no translated GPU program for ") + program_identity("PS", desc.ps) + ": " +
                               kPassOverRefusalMessage;
            return;
        }
        bool defer_cold = async_cold && fsk.has_ps;
        bool fs_alias_failed = false;
        GplFragmentShaderDesc fsd{};
        fsd.has_stage = fsk.has_ps;
        fsd.samples = fsk.samples;
        fsd.sample_shading = fsk.sample_shading;
        fsd.min_sample_shading = desc.vk_multisample_state.minSampleShading;
        if (store) {
            if (record)
                (void)fs_keys.warm(*store);
            const bool preload_fs = record || gpl.gpl_preload_keys.find(fs_skey) != gpl.gpl_preload_keys.end();
            if (preload_fs) {
                GplCache::PrewarmedFs pw{};
                if (try_claim_prewarmed_fs(dev, fs_skey, fs_akey, pw, /*wait_if_in_flight=*/true)) {
                    guard_sw_bvh_fallback_under_elision(dev->ctx, pw.sw_bvh_fallback, desc.ps.hash_fnv1a, pw.program_id,
                                                        "PS");
                    remember_fault_program(pw.program_id, desc.ps.hash_fnv1a);
                    fs_slot->rt_use.store(pw.rt_use, std::memory_order_release);
                    fs_slot->lib = pw.lib;
                    fs_slot->declared_buffer_slots = std::move(pw.declared_buffer_slots);
                    fs_slot->pgo_recipe = std::move(pw.pgo_recipe);
                    fs_slot->pgo_known = pw.pgo_known;
                    if (pw.has_input_words)
                        fs_slot->publish_input_words(pw.input_words);
                    fs_slot->in_cache.store(true, std::memory_order_release);
                    fs_slot->persisted = true;
                    fs_slot->lib_ready.store(true, std::memory_order_release);
                    ++gpl.fs_built;
                    return;
                }
            }
            std::vector<uint8_t> sc_bytes;
            FsSidecar sc;
            bool alias_present = false;
            if (!preload_fs && store->lookup_alias_sidecar(fs_akey, sc_bytes, &alias_present)) {
                std::string fail_why;
                if (!decode_fs_sidecar(sc_bytes, sc)) {
                    fail_why = "sidecar decode failed";
                } else if (!reinstall_literal_samplers(dev, sc.samplers)) {
                    fail_why = "literal sampler index mismatch";
                } else {
                    remember_fault_program(sc.program_id, desc.ps.hash_fnv1a);
                    fs_slot->pgo_recipe = std::move(sc.pgo_recipe);
                    fs_slot->pgo_known = sc.has_pgo_section;
                    if (sc.has_input_words)
                        fs_slot->publish_input_words(sc.input_words);
                    fs_slot->in_cache.store(true, std::memory_order_release);
                    fs_slot->persisted = true;
                    fs_slot->ps_bytes = retain_ps_bytecode(gpl, desc.ps);
                    fs_slot->deferred = true;
                    fs_slot->alias_key = fs_akey;
                    fs_slot->identity = entry->identity;
                    return;
                }
                fs_alias_failed = true;
                record_restore_failure(dev, "GPL FS", entry->identity, fail_why);
            } else if (!preload_fs && alias_present) {
                fs_alias_failed = true;
                record_restore_failure(dev, "GPL FS", entry->identity, "dangling or corrupt content record for alias");
            } else if (!preload_fs && !gpl.gpl_preload_keys.empty()) {
                defer_cold = true;
            } else if (preload_fs) {
                std::vector<PipelineBinaryBlob> blobs;
                if (store->lookup_alias(fs_akey, sc_bytes, blobs, &alias_present)) {
                    std::string fail_why;
                    if (!decode_fs_sidecar(sc_bytes, sc)) {
                        fail_why = "sidecar decode failed";
                    } else if (!reinstall_literal_samplers(dev, sc.samplers)) {
                        fail_why = "literal sampler index mismatch";
                    } else {
                        guard_sw_bvh_fallback_under_elision(dev->ctx, sc.sw_bvh_fallback, desc.ps.hash_fnv1a,
                                                            sc.program_id, "PS");
                        fsd.stage = {VK_SHADER_STAGE_FRAGMENT_BIT, nullptr, &sc.specialisation, false, 0};
                        fsd.stage.native_v1 = sc.native_abi;
                        const auto t_d0 = std::chrono::steady_clock::now();
                        const VkPipeline restored = dev->ctx->restore_gpl_fragment_shader(fsd, blobs, fail_why);
                        timing.driver += std::chrono::steady_clock::now() - t_d0;
                        if (restored) {
                            remember_fault_program(sc.program_id, desc.ps.hash_fnv1a);
                            fs_slot->rt_use.store(sc.rt_use, std::memory_order_release);
                            fs_slot->lib = restored;
                            fs_slot->declared_buffer_slots = std::move(sc.declared_buffer_slots);
                            fs_slot->pgo_recipe = std::move(sc.pgo_recipe);
                            fs_slot->pgo_known = sc.has_pgo_section;
                            if (sc.has_input_words)
                                fs_slot->publish_input_words(sc.input_words);
                            fs_slot->in_cache.store(true, std::memory_order_release);
                            fs_slot->persisted = true;
                            fs_slot->lib_ready.store(true, std::memory_order_release);
                            ++gpl.fs_built;
                            ++gpl.binary_hits;
                            fs_restored_now = true;
                            return;
                        }
                    }
                    fs_alias_failed = true;
                    record_restore_failure(dev, "GPL FS", entry->identity, fail_why);
                } else if (alias_present) {
                    fs_alias_failed = true;
                    record_restore_failure(dev, "GPL FS", entry->identity,
                                           "dangling or corrupt content record for alias");
                }
            }
        }
        if (defer_cold) {
            fs_slot->ps_bytes = retain_ps_bytecode(gpl, desc.ps);
            fs_slot->deferred = true;
            fs_slot->deferred_cold = true;
            fs_slot->alias_key = fs_akey;
            fs_slot->identity = entry->identity;
            return;
        }
        std::vector<RecordedLiteralSampler> recorded_samplers;
        ProgramTranslation tps;
        if (fsk.has_ps) {
            TranslationContext tc = make_translation_context(dev, store ? &recorded_samplers : nullptr);
            tc.stage = ProgramStage::Pixel;
            tc.dual_src_blend = fsk.dual_src_blend;
            tc.full_precision_rt_mask = fsk.full_precision_rt_mask;
            const auto t_x0 = std::chrono::steady_clock::now();
            const bool found = find_translation(desc.ps.hash_fnv1a, desc.ps.guest_ptr, desc.ps.size_bytes, tc, tps);
            timing.xlat += std::chrono::steady_clock::now() - t_x0;
            if (!found) {
                fs_slot->refusal = std::string("no translated GPU program for ") + program_identity("PS", desc.ps) +
                                   (tps.refusal.empty() ? "" : ": " + tps.refusal);
                return;
            }
            if (tps.stage != ProgramStage::Pixel) {
                fs_slot->refusal = "the translation of the PS is of another stage";
                return;
            }
            if (tps.needs_uniform_control_flow && !dev->ctx->supports_uniform_control_flow()) {
                fs_slot->refusal =
                    "the translation of the PS needs VK_KHR_shader_subgroup_uniform_control_flow, which this "
                    "device lacks";
                return;
            }
            if (tps.needs_image_int64_atomics && !dev->ctx->supports_image_int64_atomics()) {
                fs_slot->refusal =
                    "the translation of the PS needs 64-bit image atomics (shaderImageInt64Atomics), which "
                    "this device lacks";
                return;
            }
            if (tps.launch != LaunchLayout::RootRegisters) {
                fs_slot->refusal =
                    "the translation of the PS reads a root table (only the builder's compute programs do)";
                return;
            }
            guard_sw_bvh_fallback_under_elision(dev->ctx, tps.sw_bvh_fallback, desc.ps.hash_fnv1a, tps.program_id,
                                                "PS");
            fsd.stage = {VK_SHADER_STAGE_FRAGMENT_BIT, &tps.spirv, &tps.specialisation, false,
                         graphics_required_subgroup(ProgramStage::Pixel, tps)};
            fsd.stage.native_v1 = tps.native_abi;
            fs_slot->code_hash = fnv1a(tps.spirv.data(), tps.spirv.size() * 4);
            fs_slot->spec_hash =
                fnv1a(tps.specialisation.data(), tps.specialisation.size() * sizeof(tps.specialisation[0]));
        }
        const PipelineRtUse fs_rt_use = fsk.has_ps ? spirv_uses_ray_query(tps.spirv) : PipelineRtUse::NoRt;
        fs_slot->rt_use.store(fs_rt_use, std::memory_order_release);
        StoreKey fs_ckey{};
        bool fs_restore_failed = fs_alias_failed;
        if (store) {
            const bool preload_fs = record || gpl.gpl_preload_keys.find(fs_skey) != gpl.gpl_preload_keys.end();
            fs_ckey = content_key_fs(fsk, tps, recorded_samplers, dev->ctx->vrs());
            if (!fs_alias_failed) {
                std::vector<uint8_t> sc_bytes;
                std::vector<PipelineBinaryBlob> blobs;
                FsSidecar sc;
                if (store->lookup(fs_ckey, sc_bytes, blobs)) {
                    std::string fail_why;
                    if (!decode_fs_sidecar(sc_bytes, sc)) {
                        fail_why = "sidecar decode failed";
                    } else if (!reinstall_literal_samplers(dev, sc.samplers)) {
                        fail_why = "literal sampler index mismatch";
                    } else if (!preload_fs) {
                        remember_fault_program(tps.program_id, desc.ps.hash_fnv1a);
                        PgoStageRecipe ps_recipe = recipe_from_translation(tps);
                        if ((pgo_specialize_enabled() || record) && !sc.has_pgo_section)
                            (void)upgrade_fs_sidecar_pgo(*store, fs_ckey, sc, ps_recipe, blobs);
                        upgrade_fs_sidecar_input_words(dev, fs_ckey, sc, tps);
                        fs_slot->publish_from_translation(fsk.ps_hash, tps);
                        fs_slot->persisted = fs_keys.put(*store, fs_ckey);
                        fs_slot->pgo_recipe = std::move(ps_recipe);
                        fs_slot->pgo_known = true;
                        fs_slot->in_cache = true;
                        fs_slot->ps_bytes = retain_ps_bytecode(gpl, desc.ps);
                        fs_slot->deferred = true;
                        fs_slot->alias_key = fs_akey;
                        fs_slot->identity = entry->identity;
                        return;
                    } else {
                        GplFragmentShaderDesc rfsd = fsd;
                        rfsd.stage = {VK_SHADER_STAGE_FRAGMENT_BIT, nullptr, &sc.specialisation, false, 0};
                        rfsd.stage.native_v1 = sc.native_abi;
                        const auto t_d0 = std::chrono::steady_clock::now();
                        const VkPipeline restored = dev->ctx->restore_gpl_fragment_shader(rfsd, blobs, fail_why);
                        timing.driver += std::chrono::steady_clock::now() - t_d0;
                        if (restored) {
                            remember_fault_program(tps.program_id, desc.ps.hash_fnv1a);
                            PgoStageRecipe ps_recipe = recipe_from_translation(tps);
                            if ((pgo_specialize_enabled() || record) && !sc.has_pgo_section)
                                (void)upgrade_fs_sidecar_pgo(*store, fs_ckey, sc, ps_recipe, blobs);
                            upgrade_fs_sidecar_input_words(dev, fs_ckey, sc, tps);
                            fs_slot->publish_from_translation(fsk.ps_hash, tps);
                            fs_slot->persisted = fs_keys.put(*store, fs_ckey);
                            fs_slot->lib = restored;
                            fs_slot->declared_buffer_slots = std::move(tps.declared_buffer_slots);
                            fs_slot->pgo_recipe = std::move(ps_recipe);
                            fs_slot->pgo_known = true;
                            fs_slot->in_cache.store(true, std::memory_order_release);
                            fs_slot->lib_ready.store(true, std::memory_order_release);
                            ++gpl.fs_built;
                            ++gpl.binary_hits;
                            fs_restored_now = true;
                            return;
                        }
                    }
                    fs_restore_failed = true;
                    record_restore_failure(dev, "GPL FS", entry->identity, fail_why);
                } else if (store->contains(fs_ckey)) {
                    fs_restore_failed = true;
                    record_restore_failure(dev, "GPL FS", entry->identity, "corrupt content record");
                }
            }
        }
        std::string why;
        std::vector<PipelineBinaryBlob> captured;
        bool fs_driver_in_cache = false;
        const auto t_d0 = std::chrono::steady_clock::now();
        fs_slot->lib = dev->ctx->create_gpl_fragment_shader(
            fsd, why, dev->vk_cache, runtime_config().time_pipelines ? &fs_driver_in_cache : nullptr, cname,
            store ? &captured : nullptr);
        timing.driver += std::chrono::steady_clock::now() - t_d0;
        if (!fs_slot->lib) {
            fs_slot->refusal = why;
            return;
        }
        if (fs_driver_in_cache)
            fs_slot->in_cache.store(true, std::memory_order_release);
        fs_compiled_now = fsk.has_ps;
        if (store) {
            ++gpl.binary_misses;
            if (!captured.empty()) {
                // Offline prebuild always emits v5 sidecars (with full descriptor-metadata slot recipes) so
                // shipped caches never need live runtime backfill translation when PGO is enabled.
                const bool pgo_on = pgo_specialize_enabled() || record;
                const FsSidecar sc_out =
                    fs_sidecar_of(tps, std::move(recorded_samplers),
                                  pgo_on ? recipe_from_translation(tps) : PgoStageRecipe{}, {}, fs_rt_use, pgo_on);
                SidecarWriter sw;
                encode_fs_sidecar(sc_out, sw);
                if (store->put(fs_ckey, sw.data(), sw.size(), captured, fs_restore_failed))
                    fs_slot->persisted = fs_keys.put(*store, fs_ckey);
            }
        } else {
            fs_slot->persisted = true;
            fs_compiled = fsk.has_ps;
        }
        fs_slot->declared_buffer_slots = std::move(tps.declared_buffer_slots);
        fs_slot->pgo_recipe = recipe_from_translation(tps);
        fs_slot->pgo_known = true;
        fs_slot->publish_from_translation(fsk.ps_hash, tps);
        fs_slot->lib_ready.store(true, std::memory_order_release);
        ++gpl.fs_built;
    });
    if (!fs_slot->deferred && !fs_slot->lib)
        return refuse(fs_slot->refusal);
    if (record && fs_slot->deferred) {
        ensure_fs_lib(dev, *fs_slot);
        if (!fs_slot->lib)
            return refuse(fs_slot->refusal);
    }

    // 2. Pre-rasterisation shader library (VS/MS + optional HS/DS/GS or generated rect-list GS)
    GplCache::PrKey prk = make_pr_key(desc);
    // When CreatePipelineState runs on a warm store (preloaded manifest or stored FS alias whose legacy
    // sidecar lacks input_words), never translate the PS eagerly on the creating thread; defer pruning to
    // materialize_graphics() (which builds the FS library once first).
    const bool defer_legacy_prune =
        !record && allow_prune && prune_dead_exports_enabled() && !stage_is_overridden(desc) && desc.ps.present() &&
        !desc.hs.present() && !desc.ds.present() && !desc.gs.present() &&
        (async_cold || (dev->ctx->binary_store() && (!gpl.gpl_preload_keys.empty() || has_stored_fs_alias(dev, desc))));
    if (allow_prune)
        link_live_outputs(dev, desc, prk, /*allow_translate=*/!defer_legacy_prune);
    const bool retry_prune_on_materialize = defer_legacy_prune && !prk.prune_outputs;
    GplCache::PrKey upgrade_prk{};
    if (!record && prk.prune_outputs && dev->ctx->binary_store() && !pr_key_warm_in_store(dev, prk)) {
        GplCache::PrKey generic_prk = prk;
        generic_prk.prune_outputs = false;
        generic_prk.live_outputs = {};
        if (pr_key_warm_in_store(dev, generic_prk)) {
            upgrade_prk = prk;
            prk = generic_prk;
        }
    }
    auto pr_slot = gpl.pr.get_or_add(prk);
    bool pr_compiled = false;
    bool pr_compiled_now = false;
    bool pr_restored_now = false;
    std::call_once(pr_slot->built, [&] {
        PipelineBinaryStore* store = dev->ctx->binary_store();
        const StoreKey pr_skey = store_key_pr(prk);
        const auto pr_keys = pr_aliases(prk, dev->ctx->vrs());
        const StoreKey pr_akey = pr_keys.active;
        pr_slot->store_key = pr_skey;
        pr_slot->prk = prk;
        auto check_pr_passed_over = [&](const char* stage_name, const ShaderProgramRef& ref) -> bool {
            if (ref.present() && __builtin_expect(is_program_passed_over(ref.hash_fnv1a), 0)) {
                pr_slot->refusal = std::string("no translated GPU program for ") + program_identity(stage_name, ref) +
                                   ": " + kPassOverRefusalMessage;
                return true;
            }
            return false;
        };
        if ((mesh ? check_pr_passed_over("MS", desc.ms) : check_pr_passed_over("VS", desc.vs)) ||
            check_pr_passed_over("HS", desc.hs) || check_pr_passed_over("DS", desc.ds) ||
            check_pr_passed_over("GS", desc.gs))
            return;
        bool defer_cold = async_cold || retry_prune_on_materialize;
        bool pr_alias_failed = false;
        if (store) {
            if (record)
                (void)pr_keys.warm(*store);
            const bool preload_pr = record || gpl.gpl_preload_keys.find(pr_skey) != gpl.gpl_preload_keys.end();
            if (preload_pr) {
                GplCache::PrewarmedPr pw{};
                if (try_claim_prewarmed_pr(dev, pr_skey, pr_akey, pw, /*wait_if_in_flight=*/true)) {
                    guard_sw_bvh_fallback_under_elision(dev->ctx, pw.sw_bvh_fallback, prk.main_hash,
                                                        pw.program_ids.empty() ? 0u : pw.program_ids[0].first, "PR");
                    for (const auto& [pid, ph] : pw.program_ids)
                        remember_fault_program(pid, ph);
                    pr_slot->lib = pw.lib;
                    pr_slot->root_key = pw.root_key;
                    pr_slot->vs_inputs = std::move(pw.vs_inputs);
                    pr_slot->declared_buffer_slots = std::move(pw.declared_buffer_slots);
                    pr_slot->rt_use.store(pw.rt_use, std::memory_order_release);
                    pr_slot->in_cache.store(true, std::memory_order_release);
                    pr_slot->persisted = true;
                    pr_slot->lib_ready.store(true, std::memory_order_release);
                    ++gpl.pr_built;
                    return;
                }
            }
            std::vector<uint8_t> sc_bytes;
            PrSidecar sc;
            bool alias_present = false;
            if (!preload_pr && store->lookup_alias_sidecar(pr_akey, sc_bytes, &alias_present)) {
                std::string fail_why;
                if (!decode_pr_sidecar(sc_bytes, sc)) {
                    fail_why = "sidecar decode failed";
                } else if (!reinstall_literal_samplers(dev, sc.samplers)) {
                    fail_why = "literal sampler index mismatch";
                } else {
                    // S3: do not publish unvalidated root_key / vs_inputs from lookup_alias_sidecar;
                    // ensure_pr_lib populates them from the validated or rebuilt PR record before VI/link.
                    pr_slot->in_cache.store(true, std::memory_order_release);
                    pr_slot->persisted = true;
                    capture_pr_deferred_stages(*pr_slot, desc, mesh);
                    pr_slot->deferred = true;
                    pr_slot->alias_key = pr_akey;
                    pr_slot->identity = entry->identity;
                    return;
                }
                pr_alias_failed = true;
                record_restore_failure(dev, "GPL PR", entry->identity, fail_why);
            } else if (!preload_pr && alias_present) {
                pr_alias_failed = true;
                record_restore_failure(dev, "GPL PR", entry->identity, "dangling or corrupt content record for alias");
            } else if (!preload_pr && (!gpl.gpl_preload_keys.empty() || (!record && prk.prune_outputs))) {
                defer_cold = true;
            } else if (preload_pr) {
                std::vector<PipelineBinaryBlob> blobs;
                if (store->lookup_alias(pr_akey, sc_bytes, blobs, &alias_present)) {
                    std::string fail_why;
                    if (!decode_pr_sidecar(sc_bytes, sc)) {
                        fail_why = "sidecar decode failed";
                    } else if (!reinstall_literal_samplers(dev, sc.samplers)) {
                        fail_why = "literal sampler index mismatch";
                    } else {
                        guard_sw_bvh_fallback_under_elision(dev->ctx, sc.sw_bvh_fallback, prk.main_hash,
                                                            sc.stages.empty() ? 0u : sc.stages[0].program_id, "PR");
                        GplPreRasterDesc rprd{};
                        rprd.polygon_mode = prk.polygon_mode;
                        rprd.depth_clamp_enable = prk.depth_clamp;
                        rprd.conservative_raster = prk.conservative_raster;
                        rprd.patch_control_points = prk.patch_control_points;
                        rprd.stage_count = uint32_t(sc.stages.size());
                        for (uint32_t i = 0; i < rprd.stage_count; ++i) {
                            rprd.stages[i] = {sc.stages[i].stage, nullptr, &sc.stages[i].specialisation,
                                              sc.stages[i].full_subgroups, sc.stages[i].required_subgroup_size};
                            rprd.stages[i].native_v1 = sc.stages[i].native_v1;
                        }
                        const auto t_d0 = std::chrono::steady_clock::now();
                        const VkPipeline restored = dev->ctx->restore_gpl_pre_raster(rprd, blobs, fail_why);
                        timing.driver += std::chrono::steady_clock::now() - t_d0;
                        if (restored) {
                            for (const auto& st : sc.stages)
                                remember_fault_program(st.program_id, st.program_hash);
                            pr_slot->lib = restored;
                            pr_slot->root_key = sc.root_key;
                            pr_slot->vs_inputs = std::move(sc.vs_inputs);
                            pr_slot->declared_buffer_slots = std::move(sc.declared_buffer_slots);
                            pr_slot->rt_use.store(sc.rt_use, std::memory_order_release);
                            pr_slot->in_cache.store(true, std::memory_order_release);
                            pr_slot->persisted = true;
                            pr_slot->lib_ready.store(true, std::memory_order_release);
                            ++gpl.pr_built;
                            ++gpl.binary_hits;
                            pr_restored_now = true;
                            return;
                        }
                    }
                    pr_alias_failed = true;
                    record_restore_failure(dev, "GPL PR", entry->identity, fail_why);
                } else if (alias_present) {
                    pr_alias_failed = true;
                    record_restore_failure(dev, "GPL PR", entry->identity,
                                           "dangling or corrupt content record for alias");
                }
            }
        }
        if (defer_cold) {
            capture_pr_deferred_stages(*pr_slot, desc, mesh);
            pr_slot->deferred = true;
            pr_slot->deferred_cold = true;
            pr_slot->alias_key = pr_akey;
            pr_slot->identity = entry->identity;
            return;
        }
        std::vector<RecordedLiteralSampler> recorded_samplers;
        TranslationContext tc = make_translation_context(dev, store ? &recorded_samplers : nullptr);
        struct Named {
            const char* name;
            const ShaderProgramRef* ref;
            ProgramStage stage;
            VkShaderStageFlagBits vk;
        };
        const Named pre_order[4] = {mesh ? Named{"MS", &desc.ms, ProgramStage::Mesh, VK_SHADER_STAGE_MESH_BIT_EXT}
                                         : Named{"VS", &desc.vs, ProgramStage::Vertex, VK_SHADER_STAGE_VERTEX_BIT},
                                    {"HS", &desc.hs, ProgramStage::Hull, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT},
                                    {"DS", &desc.ds, ProgramStage::Domain, VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT},
                                    {"GS", &desc.gs, ProgramStage::Geometry, VK_SHADER_STAGE_GEOMETRY_BIT}};
        ProgramTranslation t[4];
        GplPreRasterDesc prd{};
        prd.polygon_mode = prk.polygon_mode;
        prd.depth_clamp_enable = prk.depth_clamp;
        prd.conservative_raster = prk.conservative_raster;
        prd.patch_control_points = prk.patch_control_points;
        PrSidecar sc_out{};
        PipelineRtUse pr_rt_use = PipelineRtUse::NoRt;
        for (int i = 0; i < 4; ++i) {
            const Named& n = pre_order[i];
            if (!n.ref->present())
                continue;
            configure_stage_translation(tc, n.stage, prk.vertex_payload, rect,
                                        prk.prune_outputs ? &prk.live_outputs : nullptr);
            const auto t_x0 = std::chrono::steady_clock::now();
            const bool found = find_translation(n.ref->hash_fnv1a, n.ref->guest_ptr, n.ref->size_bytes, tc, t[i]);
            timing.xlat += std::chrono::steady_clock::now() - t_x0;
            if (!found) {
                pr_slot->refusal = std::string("no translated GPU program for ") + program_identity(n.name, *n.ref) +
                                   (t[i].refusal.empty() ? "" : ": " + t[i].refusal);
                return;
            }
            if (t[i].stage != n.stage) {
                pr_slot->refusal = std::string("the translation of the ") + n.name + " is of another stage";
                return;
            }
            if (t[i].needs_uniform_control_flow && !dev->ctx->supports_uniform_control_flow()) {
                pr_slot->refusal = std::string("the translation of the ") + n.name +
                                   " needs VK_KHR_shader_subgroup_uniform_control_flow, which this device lacks";
                return;
            }
            if (t[i].needs_image_int64_atomics && !dev->ctx->supports_image_int64_atomics()) {
                pr_slot->refusal = std::string("the translation of the ") + n.name +
                                   " needs 64-bit image atomics (shaderImageInt64Atomics), which this device lacks";
                return;
            }
            if (t[i].launch != LaunchLayout::RootRegisters) {
                pr_slot->refusal = std::string("the translation of the ") + n.name +
                                   " reads a root table (only the builder's compute programs do)";
                return;
            }
            if (n.stage == ProgramStage::Mesh)
                if (const std::string why = mesh_limits_refusal(t[i], dev->ctx->mesh_limits()); !why.empty()) {
                    pr_slot->refusal = why;
                    return;
                }
            const bool full_sg = n.stage == ProgramStage::Mesh && t[i].full_subgroups;
            const uint32_t req_sg = graphics_required_subgroup(n.stage, t[i]);
            prd.stages[prd.stage_count++] = {n.vk, &t[i].spirv, &t[i].specialisation, full_sg, req_sg, t[i].native_abi};
            sc_out.stages.push_back({n.vk, full_sg, req_sg, t[i].program_id, n.ref->hash_fnv1a, t[i].specialisation});
            sc_out.stages.back().native_v1 = t[i].native_abi;
            guard_sw_bvh_fallback_under_elision(dev->ctx, t[i].sw_bvh_fallback, n.ref->hash_fnv1a, t[i].program_id,
                                                n.name);
            sc_out.sw_bvh_fallback |= t[i].sw_bvh_fallback;
            merge_declared_buffer_slots(sc_out.declared_buffer_slots, t[i].declared_buffer_slots);
            pr_rt_use = combine_pipeline_rt_use(pr_rt_use, spirv_uses_ray_query(t[i].spirv));
            if (tc.rect_list_stage) {
                if (desc.gs.present() || desc.hs.present()) {
                    pr_slot->refusal = "a rect list with its own geometry or tessellation stage";
                    return;
                }
                if (t[i].rect_stage.empty()) {
                    pr_slot->refusal =
                        "topology type 0x13 (rect list), and the vertex program's translation did not hand "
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
        pr_slot->root_key = t[0].root_key;
        pr_slot->vs_inputs = t[0].inputs;
        pr_slot->declared_buffer_slots = sc_out.declared_buffer_slots;
        pr_slot->rt_use.store(pr_rt_use, std::memory_order_release);
        for (uint32_t i = 0; i < prd.stage_count; ++i) {
            if (const auto* c = prd.stages[i].spirv)
                pr_slot->code_hash = pr_slot->code_hash * 31 + fnv1a(c->data(), c->size() * 4);
            if (const auto* sp = prd.stages[i].specialisation)
                pr_slot->spec_hash = pr_slot->spec_hash * 31 + fnv1a(sp->data(), sp->size() * sizeof((*sp)[0]));
        }
        StoreKey pr_ckey{};
        bool pr_restore_failed = pr_alias_failed;
        if (store) {
            const bool preload_pr = record || gpl.gpl_preload_keys.find(pr_skey) != gpl.gpl_preload_keys.end();
            pr_ckey =
                content_key_pr(prk, prd, pr_slot->root_key, pr_slot->vs_inputs, recorded_samplers, dev->ctx->vrs());
            if (!pr_alias_failed) {
                std::vector<uint8_t> sc_bytes;
                std::vector<PipelineBinaryBlob> blobs;
                PrSidecar sc;
                if (store->lookup(pr_ckey, sc_bytes, blobs)) {
                    std::string fail_why;
                    if (!decode_pr_sidecar(sc_bytes, sc)) {
                        fail_why = "sidecar decode failed";
                    } else if (!reinstall_literal_samplers(dev, sc.samplers)) {
                        fail_why = "literal sampler index mismatch";
                    } else if (!preload_pr) {
                        for (const auto& st : sc_out.stages)
                            remember_fault_program(st.program_id, st.program_hash);
                        pr_slot->persisted = pr_keys.put(*store, pr_ckey);
                        pr_slot->in_cache = true;
                        capture_pr_deferred_stages(*pr_slot, desc, mesh);
                        pr_slot->deferred = true;
                        pr_slot->alias_key = pr_akey;
                        pr_slot->identity = entry->identity;
                        return;
                    } else {
                        guard_sw_bvh_fallback_under_elision(dev->ctx, sc.sw_bvh_fallback, prk.main_hash,
                                                            sc.stages.empty() ? 0u : sc.stages[0].program_id, "PR");
                        GplPreRasterDesc rprd{};
                        rprd.polygon_mode = prk.polygon_mode;
                        rprd.depth_clamp_enable = prk.depth_clamp;
                        rprd.conservative_raster = prk.conservative_raster;
                        rprd.patch_control_points = prk.patch_control_points;
                        rprd.stage_count = uint32_t(sc.stages.size());
                        for (uint32_t i = 0; i < rprd.stage_count; ++i) {
                            rprd.stages[i] = {sc.stages[i].stage, nullptr, &sc.stages[i].specialisation,
                                              sc.stages[i].full_subgroups, sc.stages[i].required_subgroup_size};
                            rprd.stages[i].native_v1 = sc.stages[i].native_v1;
                        }
                        const auto t_d0 = std::chrono::steady_clock::now();
                        const VkPipeline restored = dev->ctx->restore_gpl_pre_raster(rprd, blobs, fail_why);
                        timing.driver += std::chrono::steady_clock::now() - t_d0;
                        if (restored) {
                            for (const auto& st : sc_out.stages)
                                remember_fault_program(st.program_id, st.program_hash);
                            pr_slot->persisted = pr_keys.put(*store, pr_ckey);
                            pr_slot->lib = restored;
                            pr_slot->in_cache.store(true, std::memory_order_release);
                            pr_slot->lib_ready.store(true, std::memory_order_release);
                            ++gpl.pr_built;
                            ++gpl.binary_hits;
                            pr_restored_now = true;
                            return;
                        }
                    }
                    pr_restore_failed = true;
                    record_restore_failure(dev, "GPL PR", entry->identity, fail_why);
                } else if (store->contains(pr_ckey)) {
                    pr_restore_failed = true;
                    record_restore_failure(dev, "GPL PR", entry->identity, "corrupt content record");
                }
            }
        }
        std::string why;
        std::vector<PipelineBinaryBlob> captured;
        bool pr_driver_in_cache = false;
        const auto t_d0 = std::chrono::steady_clock::now();
        pr_slot->lib = dev->ctx->create_gpl_pre_raster(prd, why, dev->vk_cache,
                                                       runtime_config().time_pipelines ? &pr_driver_in_cache : nullptr,
                                                       cname, store ? &captured : nullptr);
        timing.driver += std::chrono::steady_clock::now() - t_d0;
        if (!pr_slot->lib) {
            pr_slot->refusal = why;
            return;
        }
        if (pr_driver_in_cache)
            pr_slot->in_cache.store(true, std::memory_order_release);
        pr_compiled_now = true;
        if (store) {
            ++gpl.binary_misses;
            if (!captured.empty()) {
                sc_out.root_key = pr_slot->root_key;
                sc_out.vs_inputs = pr_slot->vs_inputs;
                sc_out.samplers = std::move(recorded_samplers);
                sc_out.rt_use = pr_rt_use;
                SidecarWriter sw;
                encode_pr_sidecar(sc_out, sw);
                if (store->put(pr_ckey, sw.data(), sw.size(), captured, pr_restore_failed))
                    pr_slot->persisted = pr_keys.put(*store, pr_ckey);
            }
        } else {
            pr_slot->persisted = true;
            pr_compiled = true;
        }
        pr_slot->lib_ready.store(true, std::memory_order_release);
        ++gpl.pr_built;
    });
    if (!pr_slot->deferred && !pr_slot->lib)
        return refuse(pr_slot->refusal);
    if (record && pr_slot->deferred) {
        ensure_pr_lib(dev, *pr_slot);
        if (!pr_slot->lib)
            return refuse(pr_slot->refusal);
    }
    const bool defer_pr_meta = !record && pr_slot->deferred;
    if (!defer_pr_meta)
        entry->root_key = pr_slot->root_key;

    // 3. Vertex input interface library (non-mesh only). When PR is deferred, validate topology/strip-cut now
    //    and build VI in materialize_graphics after ensure_pr_lib validates or rebuilds PR metadata (S3).
    VkPipeline vi_lib = VK_NULL_HANDLE;
    VkPrimitiveTopology vi_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    if (!mesh) {
        switch (desc.d3d_topology_type) {
        case 1:
            vi_topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
            break;
        case 2:
            vi_topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
            break;
        case 3:
        case kConsoleRectListType:
            vi_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
            break;
        case 4:
            return refuse("patch lists (tessellation) are not built yet");
        default:
            return refuse("topology type " + std::to_string(desc.d3d_topology_type));
        }
        if (desc.ib_strip_cut_value != 0) {
            char cut[80];
            std::snprintf(cut, sizeof cut, "an index strip-cut value (0x%x) is not built yet", desc.ib_strip_cut_value);
            return refuse(cut);
        }
        if (!defer_pr_meta) {
            std::string why;
            vi_lib = build_or_get_vi_lib(dev, vi_topology, desc.input_elements, pr_slot->vs_inputs,
                                         entry->vertex_bindings, why);
            if (!vi_lib)
                return refuse(why);
        }
    }

    // 4. Fragment output interface library
    const GplCache::FoKey fok = make_fo_key(*dev->ctx, desc);
    auto fo_slot = gpl.fo.get_or_add(fok);
    std::call_once(fo_slot->built, [&] {
        GplFragmentOutputDesc fod{};
        fod.color_format_count = fok.color_count;
        for (uint32_t i = 0; i < fok.color_count; ++i) {
            fod.color_formats[i] = fok.color_formats[i];
            fod.attachments[i] = fok.attachments[i];
        }
        fod.depth_format = fok.depth_format;
        fod.stencil_format = fok.stencil_format;
        fod.samples = fok.samples;
        fod.alpha_to_coverage = fok.alpha_to_coverage;
        fod.sample_mask = fok.sample_mask;
        fod.logic_op_enable = fok.logic_op_enable;
        fod.logic_op = fok.logic_op;
        std::string fwhy;
        fo_slot->lib = dev->ctx->create_gpl_fragment_output(fod, fwhy);
        if (!fo_slot->lib) {
            fo_slot->refusal = fwhy;
            return;
        }
        ++gpl.fo_built;
    });
    if (!fo_slot->lib)
        return refuse(fo_slot->refusal);
    const bool mono_direct_override = uses_monolithic_override(desc);
    if (!record || mono_direct_override) {
        auto qmi = std::make_shared<PipelineEntry::QuadMaskGfxInfo>();
        qmi->is_gpl = true;
        qmi->mono_direct_override = mono_direct_override;
        qmi->mesh = mesh;
        qmi->pr_slot = pr_slot;
        qmi->fs_slot = fs_slot;
        qmi->base_prk = prk;
        qmi->base_fsk = fsk;
        qmi->base_fok = fok;
        qmi->vi_lib = vi_lib;
        qmi->fo_lib = fo_slot->lib;
        qmi->vi_topology = vi_topology;
        if (!mesh && !vi_lib)
            qmi->input_elements = desc.input_elements;
        qmi->min_sample_shading = desc.vk_multisample_state.minSampleShading;
        if (!record) {
            qmi->ps_bytes = fs_slot->deferred ? fs_slot->ps_bytes : retain_ps_bytecode(gpl, desc.ps);
            if (mesh && desc.ms.present())
                qmi->ms_bytes = retain_ps_bytecode(gpl, desc.ms);
        }
        if (mono_direct_override) {
            auto saved = make_saved_graphics_desc(desc);
            saved->vi_topology = vi_topology;
            saved->desc_hash = hash_graphics_pipeline_desc(desc);
            saved->root_key = root_key_of(desc.raw_root_signature);
            qmi->non_gpl_desc = std::move(saved);
        }
        entry->quad_mask_info = std::move(qmi);
    }

    // Link now if both shader libraries are resident. Otherwise creation or bind starts the deferred link.
    entry->mesh = mesh;
    entry->pr_bound_flag = &pr_slot->bound;
    entry->fs_bound_flag = &fs_slot->bound;
    entry->pr_slot_ref = pr_slot.get();
    entry->fs_slot_ref = fs_slot.get();
    const bool after_boot = !record && gpl.boot_drain_done.load(std::memory_order_acquire);
    const bool pr_unmaterialized = pr_slot->deferred && !pr_slot->lib_ready.load(std::memory_order_acquire);
    const bool fs_unmaterialized =
        fsk.has_ps && fs_slot->deferred && !fs_slot->lib_ready.load(std::memory_order_acquire);
    const bool pr_cold = pr_compiled_now || (pr_unmaterialized && pr_slot->deferred_cold);
    const bool fs_cold = fsk.has_ps && (fs_compiled_now || (fs_unmaterialized && fs_slot->deferred_cold));
    const bool pr_lazy = !pr_cold && (pr_restored_now || (pr_unmaterialized && !pr_slot->deferred_cold));
    const bool fs_lazy = fsk.has_ps && !fs_cold && (fs_restored_now || (fs_unmaterialized && !fs_slot->deferred_cold));
    if (out_miss) {
        out_miss->pr_cold_compile = pr_cold;
        out_miss->fs_cold_compile = fs_cold;
        out_miss->pr_lazy_restore = pr_lazy;
        out_miss->fs_lazy_restore = fs_lazy;
    }
    const bool defer_post_boot = after_boot && dev->ctx->binary_store() != nullptr;
    if (!record && (pr_slot->deferred || fs_slot->deferred || defer_post_boot)) {
        auto dlink = std::make_shared<DeferredGplLink>(
            DeferredGplLink{pr_slot, fs_slot, vi_lib, fo_slot->lib, vi_topology,
                            (!mesh && defer_pr_meta) ? desc.input_elements : std::vector<VertexInputElementDesc>{}});
        if (retry_prune_on_materialize || upgrade_prk.prune_outputs) {
            dlink->retry_prune_on_materialize = retry_prune_on_materialize;
            dlink->upgrade_prk = upgrade_prk;
            GplCache::PrSlot tmp_stages{};
            capture_pr_deferred_stages(tmp_stages, desc, mesh);
            dlink->retry_pr_stages = std::move(tmp_stages.deferred_stages);
        }
        entry->deferred_gfx = std::move(dlink);
        if (pr_slot->deferred && !retry_prune_on_materialize)
            entry->sched_pr_slot = pr_slot;
        if (fs_slot->deferred)
            entry->sched_fs_slot = fs_slot;
        entry->create_rip = rip;
        // Keep unused post-boot graphics PSOs deferred until actually drawn — even when PR & FS libraries are
        // already resident — so the tens of thousands of undrawn shader-group PSOs RAGE creates during
        // streaming never allocate driver VkPipeline VRAM or pollute gpl_used/gpl_post_boot_psos.bin.
        // materialize_graphics records manifest/miss on first draw.
        entry->compile_at_create = async_cold && !defer_post_boot && (pr_slot->deferred_cold || fs_slot->deferred_cold);
        entry->gfx_deferred = true;
        ++gpl.gfx_deferred;
        if (__builtin_expect(pgo_specialize_enabled() && fsk.has_ps, 0)) {
            std::lock_guard lock(fs_slot->recipe_mu);
            pgo_register_graphics_gpl_pso(dev, entry.get(), desc, prk, fsk, pr_slot, fs_slot, vi_lib, fo_slot->lib,
                                          mesh, fs_slot->pgo_recipe, fs_slot->pgo_known, fs_slot->alias_key);
        }
        // A brand-new exact-state PSO taking the deferred link path (even when lazy PR/FS libraries are
        // already resident) still requires a new Vulkan pipeline link if drawn during Play (S5).
        if (out_miss)
            out_miss->sync_link = true;
        return;
    }
    if (fs_slot->deferred) {
        ensure_fs_lib(dev, *fs_slot);
        if (!fs_slot->lib)
            return refuse(fs_slot->refusal);
    }
    VkPipeline libs[4];
    uint32_t lib_count = 0;
    if (!mesh)
        libs[lib_count++] = vi_lib;
    libs[lib_count++] = pr_slot->lib;
    libs[lib_count++] = fs_slot->lib;
    libs[lib_count++] = fo_slot->lib;
    std::string lwhy;
    const auto t_l0 = std::chrono::steady_clock::now();
    const VkPipeline pipe = dev->ctx->link_gpl_pipeline(libs, lib_count, lwhy);
    timing.driver += std::chrono::steady_clock::now() - t_l0;
    if (!pipe)
        return refuse(lwhy);
    if (out_miss)
        out_miss->sync_link = true;
    timing.code_hash = pr_slot->code_hash * 31 + fs_slot->code_hash;
    timing.spec_hash = pr_slot->spec_hash * 31 + fs_slot->spec_hash;
    timing.in_cache = (!pr_compiled || pr_slot->in_cache.load(std::memory_order_acquire)) &&
                      (!fs_compiled || fs_slot->in_cache.load(std::memory_order_acquire));
    entry->pipeline = pipe;
    if (!record && upgrade_prk.prune_outputs) {
        GplCache::PrSlot tmp_stages{};
        capture_pr_deferred_stages(tmp_stages, desc, mesh);
        auto up_slot = get_or_init_deferred_pr_slot(dev, upgrade_prk, entry->identity, tmp_stages.deferred_stages);
        if (!up_slot->lib_ready.load(std::memory_order_acquire) && !up_slot->in_cache.load(std::memory_order_acquire))
            entry->upgrade_pr_slot = std::move(up_slot);
    }
    entry->rt_use.store(combine_pipeline_rt_use(pr_slot->rt_use.load(std::memory_order_acquire),
                                                fs_slot->rt_use.load(std::memory_order_acquire)),
                        std::memory_order_release);
    {
        std::vector<DeclaredBufferSlot> merged = pr_slot->declared_buffer_slots;
        merge_declared_buffer_slots(merged, fs_slot->declared_buffer_slots);
        if (!merged.empty())
            dev->ctx->set_pipeline_native_buffer_slots(entry.get(), merged);
    }
    entry->prebuild_ok = !dev->ctx->binary_store() || (pr_slot->persisted && (!fsk.has_ps || fs_slot->persisted));
    if (record && !entry->prebuild_ok)
        entry->refusal = "graphics pipeline (device slot 86) for " + entry->identity +
                         ": pipeline binary was not persisted to PipelineBinaryStore";
    entry->ready.store(true, std::memory_order_release);
    ++dev->pipelines_built;
    ++gpl.fast_links;
    if (__builtin_expect(pgo_specialize_enabled() && fsk.has_ps, 0))
        pgo_register_graphics_gpl_pso(dev, entry.get(), desc, prk, fsk, pr_slot, fs_slot, vi_lib, fo_slot->lib, mesh,
                                      fs_slot->pgo_recipe, fs_slot->pgo_known, fs_slot->alias_key);
    if (pr_compiled || fs_compiled) {
        const auto t_s0 = std::chrono::steady_clock::now();
        save_pipeline_cache_now_and_then(dev);
        timing.save += std::chrono::steady_clock::now() - t_s0;
    }
}

} // namespace host::gfx::pipeline_detail
