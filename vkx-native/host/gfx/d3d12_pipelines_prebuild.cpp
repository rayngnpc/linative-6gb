#include "gfx/d3d12_pipelines_internal.h"

namespace host::gfx {
namespace pipeline_detail {

namespace {

// Per-stage offline FS build into PipelineBinaryStore: hits warm/reusable aliases and unchanged content keys without
// driver restores, and destroys temporary VkPipelines immediately after persisting.
bool prebuild_fs_to_store(XsDevice* dev, const GraphicsPipelineDesc& desc, const GplCache::FsKey& fsk,
                          std::string_view cname, bool allow_prune, bool allow_cold, std::string& refusal) {
    GplCache& gpl = ensure_gpl_cache(dev);
    auto& store = *dev->ctx->binary_store();
    const auto keys = fs_aliases(fsk, dev->ctx->vrs());
    const bool need_input_words = allow_prune && prune_dead_exports_enabled();

    auto try_warm = [&]() -> bool {
        std::vector<uint8_t> bytes;
        FsSidecar sc;
        if (!keys.warm_sidecar(store, bytes) || !decode_fs_sidecar(bytes, sc) ||
            (need_input_words && !sc.has_input_words) || !reinstall_literal_samplers(dev, sc.samplers))
            return false;
        guard_sw_bvh_fallback_under_elision(dev->ctx, sc.sw_bvh_fallback, fsk.ps_hash, sc.program_id, "PS");
        if (sc.has_input_words) {
            const auto slot = gpl.fs.get_or_add(fsk);
            slot->publish_input_words(sc.input_words);
            if (sc.stock_input_words)
                slot->publish_stock_input_words(*sc.stock_input_words);
        }
        ++gpl.binary_hits;
        return true;
    };
    if (try_warm())
        return true;
    if (!allow_cold)
        return false;

    const auto entry = gpl.gpl_stage_prebuild_entry(keys.active);
    std::call_once(entry->once, [&] {
        if (try_warm()) {
            entry->persisted = true;
            return;
        }
        std::vector<RecordedLiteralSampler> recorded_samplers;
        TranslationContext tc = make_translation_context(dev, &recorded_samplers);
        tc.stage = ProgramStage::Pixel;
        tc.dual_src_blend = fsk.dual_src_blend;
        tc.full_precision_rt_mask = fsk.full_precision_rt_mask;
        ProgramTranslation tps;
        const bool ok_tr = find_translation(desc.ps.hash_fnv1a, desc.ps.guest_ptr, desc.ps.size_bytes, tc, tps);
        if (!ok_tr) {
            entry->refusal = std::string("no translated GPU program for ") + program_identity("PS", desc.ps) +
                             (tps.refusal.empty() ? "" : ": " + tps.refusal);
            return;
        }
        if (tps.stage != ProgramStage::Pixel) {
            entry->refusal = "the translation of the PS is of another stage";
            return;
        }
        if (tps.needs_uniform_control_flow && !dev->ctx->supports_uniform_control_flow()) {
            entry->refusal =
                "the translation of the PS needs VK_KHR_shader_subgroup_uniform_control_flow, which this device lacks";
            return;
        }
        if (tps.needs_image_int64_atomics && !dev->ctx->supports_image_int64_atomics()) {
            entry->refusal =
                "the translation of the PS needs 64-bit image atomics (shaderImageInt64Atomics), which this device "
                "lacks";
            return;
        }
        if (tps.launch != LaunchLayout::RootRegisters) {
            entry->refusal = "the translation of the PS reads a root table (only the builder's compute programs do)";
            return;
        }
        guard_sw_bvh_fallback_under_elision(dev->ctx, tps.sw_bvh_fallback, desc.ps.hash_fnv1a, tps.program_id, "PS");
        const auto slot = gpl.fs.get_or_add(fsk);
        slot->publish_from_translation(desc.ps.hash_fnv1a, tps);

        const StoreKey fs_ckey = content_key_fs(fsk, tps, recorded_samplers, dev->ctx->vrs());
        ContentBuild build(gpl, fs_ckey);
        {
            std::vector<uint8_t> sc_bytes;
            FsSidecar sc;
            if (store.lookup_sidecar(fs_ckey, sc_bytes) && decode_fs_sidecar(sc_bytes, sc) &&
                reinstall_literal_samplers(dev, sc.samplers)) {
                if (!sc.has_pgo_section) {
                    sc.pgo_recipe = recipe_from_translation(tps);
                    sc.has_pgo_section = true;
                    const bool replaced = tps.has_stock_input_words && tps.stock_input_words != tps.input_words;
                    sc.has_input_words = true;
                    sc.input_words = tps.input_words;
                    if (replaced)
                        sc.stock_input_words = tps.stock_input_words;
                    SidecarWriter sw;
                    encode_fs_sidecar(sc, sw);
                    (void)store.rewrite_sidecar(fs_ckey, sw.data(), sw.size());
                } else {
                    upgrade_fs_sidecar_input_words(dev, fs_ckey, sc, tps);
                }
                entry->persisted = keys.put(store, fs_ckey);
                if (entry->persisted)
                    ++gpl.binary_hits;
                else
                    entry->refusal = "graphics pipeline (device slot 86): FS alias was not persisted";
                return;
            }
        }
        GplFragmentShaderDesc fsd{};
        fsd.has_stage = true;
        fsd.samples = fsk.samples;
        fsd.sample_shading = fsk.sample_shading;
        fsd.min_sample_shading = desc.vk_multisample_state.minSampleShading;
        fsd.stage = {VK_SHADER_STAGE_FRAGMENT_BIT, &tps.spirv, &tps.specialisation, false,
                     graphics_required_subgroup(ProgramStage::Pixel, tps)};
        fsd.stage.native_v1 = tps.native_abi;
        std::string why;
        std::vector<PipelineBinaryBlob> captured;
        ScopedVkPipeline lib(dev->ctx->device(),
                             dev->ctx->create_gpl_fragment_shader(fsd, why, dev->vk_cache, nullptr, cname, &captured));
        if (!lib.handle) {
            entry->refusal = why;
            return;
        }
        ++gpl.binary_misses;
        if (!captured.empty()) {
            const FsSidecar sc_out = fs_sidecar_of(tps, std::move(recorded_samplers), recipe_from_translation(tps), {},
                                                   spirv_uses_ray_query(tps.spirv), /*has_pgo_section=*/true);
            SidecarWriter sw;
            encode_fs_sidecar(sc_out, sw);
            if (store.put(fs_ckey, sw.data(), sw.size(), captured, false))
                entry->persisted = keys.put(store, fs_ckey);
        }
        if (!entry->persisted)
            entry->refusal = "graphics pipeline (device slot 86): FS binary was not persisted to PipelineBinaryStore";
        // Skip save_pipeline_cache_now_and_then: binary_store() is active and CAPTURE_DATA_BIT_KHR forces
        // VK_NULL_HANDLE pipelineCache, so VkPipelineCache accumulates nothing during store-backed prebuilds.
    });
    if (!entry->persisted) {
        refusal = entry->refusal;
        return false;
    }
    return true;
}

// Per-stage offline PR build into PipelineBinaryStore: hits warm/reusable aliases and unchanged content keys without
// driver restores, and destroys temporary VkPipelines immediately after persisting.
bool prebuild_pr_to_store(XsDevice* dev, const GraphicsPipelineDesc& desc, const GplCache::PrKey& prk,
                          std::string_view cname, bool mesh, bool rect, bool allow_cold,
                          std::vector<StageElement>& out_vs_inputs, std::string& refusal) {
    GplCache& gpl = ensure_gpl_cache(dev);
    auto& store = *dev->ctx->binary_store();
    const auto keys = pr_aliases(prk, dev->ctx->vrs());

    auto try_warm = [&](std::vector<StageElement>& dst_inputs) -> bool {
        std::vector<uint8_t> bytes;
        PrSidecar sc;
        if (!keys.warm_sidecar(store, bytes) || !decode_pr_sidecar(bytes, sc) ||
            !reinstall_literal_samplers(dev, sc.samplers))
            return false;
        guard_sw_bvh_fallback_under_elision(dev->ctx, sc.sw_bvh_fallback, prk.main_hash,
                                            sc.stages.empty() ? 0 : sc.stages.front().program_id, "PR");
        dst_inputs = std::move(sc.vs_inputs);
        ++gpl.binary_hits;
        return true;
    };
    if (try_warm(out_vs_inputs))
        return true;
    if (!allow_cold)
        return false;

    const auto entry = gpl.gpl_stage_prebuild_entry(keys.active);
    std::call_once(entry->once, [&] {
        if (try_warm(entry->vs_inputs)) {
            entry->persisted = true;
            return;
        }
        std::vector<RecordedLiteralSampler> recorded_samplers;
        TranslationContext tc = make_translation_context(dev, &recorded_samplers);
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
            const bool ok_tr = find_translation(n.ref->hash_fnv1a, n.ref->guest_ptr, n.ref->size_bytes, tc, t[i]);
            if (!ok_tr) {
                entry->refusal = std::string("no translated GPU program for ") + program_identity(n.name, *n.ref) +
                                 (t[i].refusal.empty() ? "" : ": " + t[i].refusal);
                return;
            }
            if (t[i].stage != n.stage) {
                entry->refusal = std::string("the translation of the ") + n.name + " is of another stage";
                return;
            }
            if (t[i].needs_uniform_control_flow && !dev->ctx->supports_uniform_control_flow()) {
                entry->refusal = std::string("the translation of the ") + n.name +
                                 " needs VK_KHR_shader_subgroup_uniform_control_flow, which this device lacks";
                return;
            }
            if (t[i].needs_image_int64_atomics && !dev->ctx->supports_image_int64_atomics()) {
                entry->refusal = std::string("the translation of the ") + n.name +
                                 " needs 64-bit image atomics (shaderImageInt64Atomics), which this device lacks";
                return;
            }
            if (t[i].launch != LaunchLayout::RootRegisters) {
                entry->refusal = std::string("the translation of the ") + n.name +
                                 " reads a root table (only the builder's compute programs do)";
                return;
            }
            if (n.stage == ProgramStage::Mesh)
                if (const std::string why = mesh_limits_refusal(t[i], dev->ctx->mesh_limits()); !why.empty()) {
                    entry->refusal = why;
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
                    entry->refusal = "a rect list with its own geometry or tessellation stage";
                    return;
                }
                if (t[i].rect_stage.empty()) {
                    entry->refusal =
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
        const StoreKey pr_ckey =
            content_key_pr(prk, prd, t[0].root_key, t[0].inputs, recorded_samplers, dev->ctx->vrs());
        const StoreKey pr_dkey = driver_binary_key_pr(prd, dev->ctx->vrs());
        ContentBuild driver_build(gpl, pr_dkey);
        ContentBuild build(gpl, pr_ckey);
        {
            std::vector<uint8_t> sc_bytes;
            PrSidecar sc;
            if (store.lookup_sidecar(pr_ckey, sc_bytes) && decode_pr_sidecar(sc_bytes, sc) &&
                reinstall_literal_samplers(dev, sc.samplers)) {
                entry->vs_inputs = std::move(sc.vs_inputs);
                entry->persisted = keys.put(store, pr_ckey);
                if (entry->persisted)
                    ++gpl.binary_hits;
                else
                    entry->refusal = "graphics pipeline (device slot 86): PR alias was not persisted";
                return;
            }
        }
        {
            StoreKey src_ckey{};
            if (gpl.find_driver_binary_ckey(pr_dkey, src_ckey)) {
                std::vector<uint8_t> src_sc;
                std::vector<PipelineBinaryBlob> reused_blobs;
                if (store.lookup(src_ckey, src_sc, reused_blobs) && !reused_blobs.empty()) {
                    PrSidecar sc_reuse = sc_out;
                    sc_reuse.root_key = t[0].root_key;
                    sc_reuse.vs_inputs = t[0].inputs;
                    sc_reuse.samplers = recorded_samplers;
                    sc_reuse.rt_use = pr_rt_use;
                    SidecarWriter sw;
                    encode_pr_sidecar(sc_reuse, sw);
                    if (store.put(pr_ckey, sw.data(), sw.size(), reused_blobs, false)) {
                        entry->vs_inputs = std::move(t[0].inputs);
                        entry->persisted = keys.put(store, pr_ckey);
                        if (entry->persisted)
                            ++gpl.binary_hits;
                        else
                            entry->refusal = "graphics pipeline (device slot 86): PR alias was not persisted";
                        return;
                    }
                }
            }
        }
        std::string why;
        std::vector<PipelineBinaryBlob> captured;
        ScopedVkPipeline lib(dev->ctx->device(),
                             dev->ctx->create_gpl_pre_raster(prd, why, dev->vk_cache, nullptr, cname, &captured));
        if (!lib.handle) {
            entry->refusal = why;
            return;
        }
        ++gpl.binary_misses;
        if (!captured.empty()) {
            sc_out.root_key = t[0].root_key;
            sc_out.vs_inputs = t[0].inputs;
            sc_out.samplers = std::move(recorded_samplers);
            sc_out.rt_use = pr_rt_use;
            SidecarWriter sw;
            encode_pr_sidecar(sc_out, sw);
            if (store.put(pr_ckey, sw.data(), sw.size(), captured, false)) {
                gpl.record_driver_binary_ckey(pr_dkey, pr_ckey);
                entry->persisted = keys.put(store, pr_ckey);
            }
        }
        entry->vs_inputs = std::move(t[0].inputs);
        if (!entry->persisted)
            entry->refusal = "graphics pipeline (device slot 86): PR binary was not persisted to PipelineBinaryStore";
        // Skip save_pipeline_cache_now_and_then: binary_store() is active and CAPTURE_DATA_BIT_KHR forces
        // VK_NULL_HANDLE pipelineCache, so VkPipelineCache accumulates nothing during store-backed prebuilds.
    });
    if (!entry->persisted) {
        refusal = entry->refusal;
        return false;
    }
    out_vs_inputs = entry->vs_inputs;
    return true;
}

// Offline GPL cache fill: validates/persists PR and FS libraries per stage directly into PipelineBinaryStore without
// restoring warm partners, creating VI/FO libraries, or fast-linking transient VkPipelines. On live/test devices
// (`prewarm_used_pipelines == true`), only handles the both-warm fast path so live-device tests keep full link
// coverage when cold.
std::optional<PrebuildResult> prebuild_graphics_to_store(XsDevice* dev, const GraphicsPipelineDesc& desc,
                                                         std::string_view name, bool allow_prune) {
    if (!dev || !dev->ctx || !dev->ctx->supports_gpl() || !dev->ctx->binary_store() ||
        dev->ctx->frame_capture().config().dispatch_packet)
        return std::nullopt;
    const bool allow_cold = !runtime_config().prewarm_used_pipelines;
    const bool ps_only = allow_cold && !desc.vs.present() && !desc.ms.present() && desc.ps.present();
    const bool mesh = desc.ms.present();
    const bool rect = desc.d3d_topology_type == kConsoleRectListType;
    if (ps_only) {
        if (desc.as.present() || desc.hs.present() || desc.ds.present() || desc.gs.present())
            return std::nullopt;
        const uint64_t hash =
            graphics_entry_key(hash_graphics_pipeline_desc(desc), root_key_of(desc.raw_root_signature), allow_prune);
        if (is_program_passed_over(desc.ps.hash_fnv1a))
            return PrebuildResult{hash, false, kPassOverRefusalMessage};
        const std::string fallback_name = name.empty() ? program_identity("PS", desc.ps) : std::string();
        const std::string_view cname = name.empty() ? std::string_view(fallback_name) : name;
        const GplCache::FsKey fsk = make_fs_key(desc);
        std::string refusal;
        if (!prebuild_fs_to_store(dev, desc, fsk, cname, allow_prune, allow_cold, refusal))
            return PrebuildResult{hash, false, std::move(refusal)};
        const StoreKey fs = store_key_fs(fsk);
        return PrebuildResult{hash, true, {}, /*has_pr=*/false, /*has_fs=*/true, 0, 0, fs.lo, fs.hi};
    }
    if (desc.as.present() ||
        (mesh && (desc.vs.present() || desc.hs.present() || desc.ds.present() || desc.gs.present() || rect ||
                  !dev->ctx->supports_mesh_shader())) ||
        (!mesh && (!desc.vs.present() || desc.ib_strip_cut_value ||
                   ((desc.d3d_topology_type < 1 || desc.d3d_topology_type > 3) && !rect))))
        return std::nullopt;
    for (const ShaderProgramRef* ref : {&desc.vs, &desc.ms, &desc.hs, &desc.ds, &desc.gs, &desc.ps})
        if (ref->present() && is_program_passed_over(ref->hash_fnv1a))
            return std::nullopt;

    const uint64_t hash =
        graphics_entry_key(hash_graphics_pipeline_desc(desc), root_key_of(desc.raw_root_signature), allow_prune);
    const std::string fallback_name =
        name.empty() ? program_identity(mesh ? "MS" : "VS", mesh ? desc.ms : desc.vs) : std::string();
    const std::string_view cname = name.empty() ? std::string_view(fallback_name) : name;

    const GplCache::FsKey fsk = make_fs_key(desc);
    std::string refusal;
    if (fsk.has_ps && !prebuild_fs_to_store(dev, desc, fsk, cname, allow_prune, allow_cold, refusal)) {
        if (!allow_cold)
            return std::nullopt;
        return PrebuildResult{hash, false, std::move(refusal)};
    }

    GplCache::PrKey prk = make_pr_key(desc);
    if (allow_prune)
        link_live_outputs(dev, desc, prk, /*allow_translate=*/false);
    std::vector<StageElement> vs_inputs;
    if (!prebuild_pr_to_store(dev, desc, prk, cname, mesh, rect, allow_cold, vs_inputs, refusal)) {
        if (!allow_cold)
            return std::nullopt;
        return PrebuildResult{hash, false, std::move(refusal)};
    }
    if (!mesh) {
        GplCache::ViKey vi;
        uint32_t bindings = 0;
        std::string why;
        vertex_input_for(desc.input_elements, vs_inputs, vi.bindings, vi.attributes, bindings, why);
        if (!why.empty()) {
            if (!allow_cold)
                return std::nullopt;
            return PrebuildResult{hash, false, std::move(why)};
        }
    }

    const StoreKey pr = store_key_pr(prk), fs = store_key_fs(fsk);
    return PrebuildResult{hash, true, {}, true, fsk.has_ps, pr.lo, pr.hi, fs.lo, fs.hi};
}

} // namespace

// Offline ahead-of-time build (prebuild_compute_pipeline): builds eagerly into PipelineBinaryStore and destroys the
// temporary VkPipeline once stored so filling all 2,689 compute programs does not accumulate 27 GiB of live pipelines.
std::shared_ptr<PipelineEntry> build_compute_prebuild(XsDevice* dev, const ComputePipelineDesc& desc,
                                                      std::string_view compile_name) {
    const uint32_t key = root_key_of(desc.raw_root_signature);
    char root[32];
    std::snprintf(root, sizeof root, " root key 0x%x", key);
    auto entry = find_or_add(dev, hash_compute_pipeline_desc(desc) ^ (uint64_t(key) * 0x9E3779B97F4A7C15ull), true,
                             program_identity("CS", desc.cs) + root);
    std::call_once(entry->prebuild_once, [&] {
        entry->program_hash = desc.cs.hash_fnv1a;
        entry->stage_hash[0] = desc.cs.hash_fnv1a;
        entry->cs_size = desc.cs.size_bytes;
        entry->cs_store_key = store_key_compute(desc.cs.hash_fnv1a, desc.cs.size_bytes);
        entry->identity = program_identity("CS", desc.cs);
        if (auto* store = dev->ctx->binary_store(); store && !is_program_passed_over(entry->program_hash)) {
            const auto keys = compute_aliases(entry->cs_store_key, entry->program_hash);
            std::vector<uint8_t> bytes;
            ComputeSidecar sc;
            if (keys.warm_sidecar(*store, bytes) && decode_compute_sidecar(bytes, sc) &&
                reinstall_literal_samplers(dev, sc.samplers)) {
                guard_sw_bvh_fallback_under_elision(dev->ctx, sc.sw_bvh_fallback, entry->program_hash, sc.program_id,
                                                    "CS");
                ++dev->gpl_cache->binary_hits;
                entry->prebuild_ok = true;
                entry->rt_use.store(sc.rt_use, std::memory_order_release);
                if (sc.image_use != PipelineImageUse::Unknown)
                    entry->image_use.store(sc.image_use, std::memory_order_release);
                return;
            }
        }
        const bool offline_store_only = dev->ctx->binary_store() && !runtime_config().prewarm_used_pipelines;
        std::chrono::steady_clock::duration t_driver{};
        ComputeBuildOutcome out =
            compile_or_restore_compute(dev, desc.cs.hash_fnv1a, desc.cs.guest_ptr, desc.cs.size_bytes, entry->identity,
                                       compile_name, false, t_driver, /*record_pgo_sidecar=*/true, offline_store_only);
        if (!out.pipeline && !(offline_store_only && out.persisted)) {
            entry->refusal = std::move(out.refusal);
            entry->prebuild_ok = false;
            return;
        }
        if (dev->ctx->binary_store() && !out.persisted) {
            if (out.pipeline)
                vkDestroyPipeline(dev->ctx->device(), out.pipeline, nullptr);
            entry->refusal = "compute pipeline (device slot 62) for " + entry->identity +
                             ": pipeline binary was not persisted to PipelineBinaryStore";
            entry->prebuild_ok = false;
            return;
        }
        entry->prebuild_ok = true;
        entry->rt_use.store(out.rt_use, std::memory_order_release);
        if (out.image_use != PipelineImageUse::Unknown)
            entry->image_use.store(out.image_use, std::memory_order_release);
        ++dev->pipelines_built;
        if (dev->ctx->binary_store()) {
            // Persisted in PipelineBinaryStore: release the driver's VkPipeline immediately so offline fills stay lean.
            if (out.pipeline)
                vkDestroyPipeline(dev->ctx->device(), out.pipeline, nullptr);
        } else {
            // No binary store (llvmpipe): keep the VkPipeline on the entry as before.
            entry->pipeline = out.pipeline;
            std::copy(out.console_group, out.console_group + 3, entry->console_group);
            entry->root_key = out.root_key;
            entry->launch = out.launch;
            entry->reads_thread_counts = out.reads_thread_counts;
            entry->has_global_store = out.has_global_store;
            entry->all_addrs_from_desc.store(out.all_addresses_from_descriptors, std::memory_order_release);
            entry->wave_groups = out.wave_groups;
            if (!out.declared_buffer_slots.empty())
                dev->ctx->set_pipeline_native_buffer_slots(entry.get(), out.declared_buffer_slots);
            entry->ready.store(true, std::memory_order_release);
        }
    });
    return entry;
}

} // namespace pipeline_detail

using namespace pipeline_detail;

PrebuildResult prebuild_graphics_pipeline(void* com_device, const GraphicsPipelineDesc& desc, std::string_view name,
                                          bool allow_prune) {
    auto* dev = static_cast<XsDevice*>(com_device);
    ensure_store_active_epoch(dev);
    if (auto hit = prebuild_graphics_to_store(dev, desc, name, allow_prune))
        return *hit;
    const auto e = build_graphics(dev, desc, 0, true, name, nullptr, allow_prune);
    // An entry the game created first may be deferred, its link running on a gfx-link worker that writes pipeline,
    // prebuild_ok, refusal and pr_slot_ref: join it (or run it) before reading any of them. A non-deferred entry is
    // whole once build_graphics returns (its call_once).
    if (e->gfx_deferred)
        materialize_graphics(dev, *e); // may replace the PR library with the pruned one (retry_prune_on_materialize)
    PrebuildResult r{e->hash, e->pipeline != VK_NULL_HANDLE && e->prebuild_ok, e->refusal};
    if (e->gfx_deferred && e->pipeline && !e->prebuild_ok)
        r.why = "pipeline binary was not persisted to PipelineBinaryStore";
    // The libraries the pipeline was linked from (set before `built`/`ready`: build_graphics, materialize_graphics).
    const auto* pr = static_cast<const GplCache::PrSlot*>(e->pr_slot_ref);
    if (pr) {
        r.has_pr = true;
        r.pr_lo = pr->store_key.lo;
        r.pr_hi = pr->store_key.hi;
    } else if (r.built && uses_monolithic_override(desc)) {
        // Overridden mesh pipelines build and persist monolithically rather than as GPL PR/FS libraries;
        // credit their generic PR/FS manifest keys once the monolithic binary is persisted so replay certifies them
        // without re-trying every captured PSO permutation sharing those stage hashes.
        const StoreKey pr_skey = store_key_pr(make_pr_key(desc));
        r.has_pr = true;
        r.pr_lo = pr_skey.lo;
        r.pr_hi = pr_skey.hi;
    }
    const auto* fs = static_cast<const GplCache::FsSlot*>(e->fs_slot_ref);
    if (fs && e->has_ps) {
        r.has_fs = true;
        r.fs_lo = fs->store_key.lo;
        r.fs_hi = fs->store_key.hi;
    } else if (r.built && e->has_ps && uses_monolithic_override(desc)) {
        const StoreKey fs_skey = store_key_fs(make_fs_key(desc));
        r.has_fs = true;
        r.fs_lo = fs_skey.lo;
        r.fs_hi = fs_skey.hi;
    }
    return r;
}
bool quad_sample_mask_fs_stored(void* com_device, const GraphicsPipelineDesc& desc) {
    auto* dev = static_cast<XsDevice*>(com_device);
    if (!dev || !dev->ctx)
        return false;
    PipelineBinaryStore* store = dev->ctx->binary_store();
    if (!store)
        return false;
    GplCache::FsKey fsk = make_fs_key(desc);
    fsk.quad_sample_mask = true;
    const PipelineAliases keys = fs_aliases(fsk, dev->ctx->vrs());
    return store->contains_alias(keys.active) || store->contains_alias(keys.reusable);
}

PrebuildResult prebuild_quad_sample_mask_fs(void* com_device, const GraphicsPipelineDesc& desc, std::string_view name) {
    PrebuildResult r{};
    auto* dev = static_cast<XsDevice*>(com_device);
    ensure_store_active_epoch(dev);
    if (!dev || !dev->ctx) {
        r.why = "quad_sample_mask prebuild requires a device";
        return r;
    }
    if (!dev->ctx->supports_gpl()) {
        r.why = "device lacks VK_EXT_graphics_pipeline_library";
        return r;
    }
    GplCache& gpl = ensure_gpl_cache(dev);
    GplCache::FsKey fsk = make_fs_key(desc);
    fsk.quad_sample_mask = true;
    const StoreKey fs_skey = store_key_fs(fsk);
    const StoreKey fs_akey = fs_aliases(fsk, dev->ctx->vrs()).active;
    r.key = fs_skey.lo;
    r.has_fs = true;
    r.fs_lo = fs_skey.lo;
    r.fs_hi = fs_skey.hi;
    if (desc.ps.present() && __builtin_expect(is_program_passed_over(desc.ps.hash_fnv1a), 0)) {
        r.why = kPassOverRefusalMessage;
        return r;
    }
    const std::string qsm_id =
        (name.empty() ? (desc.ps.present() ? program_identity("PS", desc.ps) : std::string("depth-only"))
                      : std::string(name)) +
        " [quad-sample-mask]";
    if (dev->ctx->binary_store()) {
        // Deduplicate offline prebuild separately from `gpl.fs` so temporary VkPipelines are destroyed after store
        // validation/persistence without consuming `FsSlot::built` for any live draw on the same device.
        auto entry = gpl.qsm_prebuild_entry(fs_akey);
        std::call_once(entry->once, [&] {
            const QsmFsBuildOutcome out =
                build_or_restore_qsm_fs(dev, fsk, desc.ps.guest_ptr, desc.ps.size_bytes,
                                        desc.vk_multisample_state.minSampleShading, qsm_id, /*try_prewarm=*/false,
                                        /*keep_lib=*/false);
            entry->persisted = out.ok && out.persisted;
            entry->refusal = out.refusal;
        });
        r.built = entry->persisted;
        if (!r.built)
            r.why = !entry->refusal.empty() ? entry->refusal : "quad_sample_mask FS binary was not persisted";
        return r;
    }
    // No binary store (llvmpipe): keep the live library on gpl.fs so runtime draws on the same device reuse it.
    auto fs_slot = gpl.fs.get_or_add(fsk);
    std::call_once(fs_slot->built, [&] {
        fs_slot->store_key = fs_skey;
        fs_slot->alias_key = fs_akey;
        fs_slot->fsk = fsk;
        fs_slot->min_sample_shading = desc.vk_multisample_state.minSampleShading;
        fs_slot->identity = qsm_id;
        QsmFsBuildOutcome out =
            build_or_restore_qsm_fs(dev, fsk, desc.ps.guest_ptr, desc.ps.size_bytes,
                                    desc.vk_multisample_state.minSampleShading, qsm_id, /*try_prewarm=*/false,
                                    /*keep_lib=*/true);
        if (!out.ok || !out.lib) {
            fs_slot->refusal = std::move(out.refusal);
            return;
        }
        fs_slot->declared_buffer_slots = std::move(out.declared_buffer_slots);
        if (out.has_input_words)
            fs_slot->publish_input_words(out.input_words);
        fs_slot->rt_use.store(out.rt_use, std::memory_order_release);
        fs_slot->all_addresses_from_descriptors.store(out.all_addresses_from_descriptors, std::memory_order_release);
        fs_slot->in_cache.store(out.in_cache, std::memory_order_release);
        fs_slot->persisted = out.persisted;
        fs_slot->lib = out.lib;
        fs_slot->lib_ready.store(true, std::memory_order_release);
    });
    r.built = fs_slot->lib != VK_NULL_HANDLE;
    if (!r.built)
        r.why = !fs_slot->refusal.empty() ? fs_slot->refusal : "quad_sample_mask FS build failed";
    return r;
}
PrebuildResult prebuild_compute_pipeline(void* com_device, const ComputePipelineDesc& desc, std::string_view name) {
    auto* dev = static_cast<XsDevice*>(com_device);
    ensure_store_active_epoch(dev);
    const auto e = build_compute_prebuild(dev, desc, name);
    return {e->hash, e->prebuild_ok, e->refusal};
}
PrebuildResult prebuild_batched_compute_pipeline(void* com_device, const ComputePipelineDesc& desc,
                                                 std::string_view name) {
    PrebuildResult r{};
    auto* dev = static_cast<XsDevice*>(com_device);
    ensure_store_active_epoch(dev);
    if (!dev || !dev->ctx || !desc.cs.present()) {
        r.why = "batched compute prebuild requires a device and compute shader";
        return r;
    }
    const StoreKey cs_skey = store_key_compute_batched(desc.cs.hash_fnv1a, desc.cs.size_bytes);
    const auto cs_keys = compute_aliases(cs_skey, desc.cs.hash_fnv1a, /*batched=*/true);
    r.key = cs_skey.lo;
    if (__builtin_expect(is_program_passed_over(desc.cs.hash_fnv1a), 0)) {
        r.why = kPassOverRefusalMessage;
        return r;
    }
    const DiagConfig& diag = dev->ctx->config().diag;
    if (__builtin_expect(diag.shader_is_overridden(desc.cs.hash_fnv1a) &&
                             !diag.shader_has_batched_override(desc.cs.hash_fnv1a),
                         0)) {
        r.why = "shader override has no .batched.spv variant for batched_compute_dispatch";
        return r;
    }
    GplCache& gpl = ensure_gpl_cache(dev);
    PipelineBinaryStore* store = dev->ctx->binary_store();
    if (store) {
        std::vector<uint8_t> sc_bytes;
        ComputeSidecar sc;
        if (cs_keys.warm_sidecar(*store, sc_bytes) && decode_compute_sidecar(sc_bytes, sc) &&
            sc.launch == LaunchLayout::RootRegisters && !sc.reads_thread_counts &&
            reinstall_literal_samplers(dev, sc.samplers)) {
            r.built = true;
            return r;
        }
    }
    std::vector<RecordedLiteralSampler> recorded_samplers;
    ProgramTranslation t;
    TranslationContext tc = make_translation_context(dev, store ? &recorded_samplers : nullptr);
    tc.stage = ProgramStage::Compute;
    tc.batched_compute_dispatch = true;
    if (!find_translation(desc.cs.hash_fnv1a, desc.cs.guest_ptr, desc.cs.size_bytes, tc, t) ||
        t.stage != ProgramStage::Compute) {
        r.why = t.refusal.empty() ? "no translated compute shader for batched_compute_dispatch" : t.refusal;
        return r;
    }
    if (t.needs_uniform_control_flow && !dev->ctx->supports_uniform_control_flow()) {
        r.why = "needs VK_KHR_shader_subgroup_uniform_control_flow";
        return r;
    }
    if (t.needs_image_int64_atomics && !dev->ctx->supports_image_int64_atomics()) {
        r.why = "needs shaderImageInt64Atomics";
        return r;
    }
    if (t.launch != LaunchLayout::RootRegisters || t.reads_thread_counts) {
        r.why = "compute shader is ineligible for batched_compute_dispatch";
        return r;
    }
    guard_sw_bvh_fallback_under_elision(dev->ctx, t.sw_bvh_fallback, desc.cs.hash_fnv1a, t.program_id, "CS");
    StoreKey cs_ckey{};
    StoreKey cs_dkey{};
    std::optional<ContentBuild> driver_build;
    std::optional<ContentBuild> build;
    if (store) {
        cs_ckey = content_key_compute(t, recorded_samplers);
        cs_dkey = driver_binary_key_compute(t);
        driver_build.emplace(gpl, cs_dkey);
        build.emplace(gpl, cs_ckey);
        if (store->contains_alias(cs_keys.active)) {
            r.built = true;
            return r;
        }
        std::vector<uint8_t> sc_bytes;
        ComputeSidecar sc;
        if (store->lookup_sidecar(cs_ckey, sc_bytes) && decode_compute_sidecar(sc_bytes, sc) &&
            sc.launch == LaunchLayout::RootRegisters && sc.native_abi == t.native_abi && !sc.reads_thread_counts &&
            reinstall_literal_samplers(dev, sc.samplers)) {
            if (cs_keys.put(*store, cs_ckey)) {
                ++gpl.binary_hits;
                r.built = true;
                return r;
            }
        }
        StoreKey src_ckey{};
        if (gpl.find_driver_binary_ckey(cs_dkey, src_ckey)) {
            std::vector<uint8_t> src_sc;
            std::vector<PipelineBinaryBlob> reused_blobs;
            if (store->lookup(src_ckey, src_sc, reused_blobs) && !reused_blobs.empty()) {
                ComputeSidecar sc_out{};
                std::copy(t.console_group, t.console_group + 3, sc_out.console_group);
                sc_out.root_key = t.root_key;
                sc_out.launch = t.launch;
                sc_out.native_abi = t.native_abi;
                sc_out.reads_thread_counts = t.reads_thread_counts;
                sc_out.wave_groups = t.wave_groups;
                sc_out.full_subgroups = t.full_subgroups;
                sc_out.required_subgroup_size = t.required_subgroup_size;
                sc_out.program_id = t.program_id;
                sc_out.specialisation = t.specialisation;
                sc_out.samplers = recorded_samplers;
                sc_out.rt_use = spirv_uses_ray_query(t.spirv);
                sc_out.image_use = spirv_uses_images(t.spirv);
                sc_out.mem_access_known = true;
                sc_out.has_global_store = t.has_global_store;
                sc_out.all_addresses_from_descriptors = t.all_addresses_from_descriptors;
                sc_out.sw_bvh_fallback = t.sw_bvh_fallback;
                SidecarWriter sw;
                encode_compute_sidecar(sc_out, sw);
                if (store->put(cs_ckey, sw.data(), sw.size(), reused_blobs, false) && cs_keys.put(*store, cs_ckey)) {
                    remember_fault_program(t.program_id, desc.cs.hash_fnv1a);
                    ++gpl.binary_hits;
                    r.built = true;
                    return r;
                }
            }
        }
    }
    std::string why;
    std::vector<PipelineBinaryBlob> captured;
    const std::string batched_cname =
        std::string(name.empty() ? program_identity("CS", desc.cs) : std::string(name)) + " [batched-cs]";
    ScopedVkPipeline pipe(dev->ctx->device(),
                          dev->ctx->create_heap_compute_pipeline(t, why, dev->vk_cache, batched_cname, nullptr,
                                                                 store ? &captured : nullptr));
    if (!pipe.handle) {
        r.why = why;
        return r;
    }
    remember_fault_program(t.program_id, desc.cs.hash_fnv1a);
    if (store) {
        ++gpl.binary_misses;
        bool persisted = false;
        if (!captured.empty()) {
            ComputeSidecar sc_out{};
            std::copy(t.console_group, t.console_group + 3, sc_out.console_group);
            sc_out.root_key = t.root_key;
            sc_out.launch = t.launch;
            sc_out.native_abi = t.native_abi;
            sc_out.reads_thread_counts = t.reads_thread_counts;
            sc_out.wave_groups = t.wave_groups;
            sc_out.full_subgroups = t.full_subgroups;
            sc_out.required_subgroup_size = t.required_subgroup_size;
            sc_out.program_id = t.program_id;
            sc_out.specialisation = t.specialisation;
            sc_out.samplers = std::move(recorded_samplers);
            sc_out.rt_use = spirv_uses_ray_query(t.spirv);
            sc_out.image_use = spirv_uses_images(t.spirv);
            sc_out.mem_access_known = true;
            sc_out.has_global_store = t.has_global_store;
            sc_out.all_addresses_from_descriptors = t.all_addresses_from_descriptors;
            sc_out.sw_bvh_fallback = t.sw_bvh_fallback;
            SidecarWriter sw;
            encode_compute_sidecar(sc_out, sw);
            if (store->put(cs_ckey, sw.data(), sw.size(), captured, false)) {
                gpl.record_driver_binary_ckey(cs_dkey, cs_ckey);
                persisted = cs_keys.put(*store, cs_ckey);
            }
        }
        r.built = persisted;
        if (!persisted)
            r.why = "batched compute binary was not persisted";
    } else {
        r.built = true;
    }
    return r;
}

bool check_compute_stage_warm(void* com_device, uint64_t program_hash, uint64_t program_size) {
    auto* dev = static_cast<XsDevice*>(com_device);
    if (!dev || !dev->ctx || runtime_config().prewarm_used_pipelines)
        return false;
    PipelineBinaryStore* store = dev->ctx->binary_store();
    if (!store || is_program_passed_over(program_hash))
        return false;
    ensure_store_active_epoch(dev);
    const StoreKey cs_skey = store_key_compute(program_hash, program_size);
    const auto keys = compute_aliases(cs_skey, program_hash);
    std::vector<uint8_t> bytes;
    ComputeSidecar sc;
    if (!keys.warm_sidecar(*store, bytes) || !decode_compute_sidecar(bytes, sc) ||
        !reinstall_literal_samplers(dev, sc.samplers))
        return false;
    guard_sw_bvh_fallback_under_elision(dev->ctx, sc.sw_bvh_fallback, program_hash, sc.program_id, "CS");
    ++ensure_gpl_cache(dev).binary_hits;
    return true;
}

bool check_pr_stages_warm(void* com_device, std::span<const GraphicsPipelineDesc> descs) {
    auto* dev = static_cast<XsDevice*>(com_device);
    if (!dev || !dev->ctx || !dev->ctx->supports_gpl() || runtime_config().prewarm_used_pipelines || descs.empty())
        return false;
    PipelineBinaryStore* store = dev->ctx->binary_store();
    if (!store)
        return false;
    ensure_store_active_epoch(dev);
    const bool vrs = dev->ctx->vrs();
    std::vector<uint8_t> bytes;
    for (const GraphicsPipelineDesc& desc : descs) {
        const ShaderProgramRef& main_ref = desc.ms.present() ? desc.ms : desc.vs;
        if (!main_ref.present() || is_program_passed_over(main_ref.hash_fnv1a))
            return false;
        const GplCache::PrKey prk = make_pr_key(desc);
        const auto keys = pr_aliases(prk, vrs);
        PrSidecar sc;
        if (!keys.warm_sidecar(*store, bytes) || !decode_pr_sidecar(bytes, sc) ||
            !reinstall_literal_samplers(dev, sc.samplers))
            return false;
        guard_sw_bvh_fallback_under_elision(dev->ctx, sc.sw_bvh_fallback, prk.main_hash,
                                            sc.stages.empty() ? 0 : sc.stages.front().program_id, "PR");
    }
    ensure_gpl_cache(dev).binary_hits.fetch_add(uint32_t(descs.size()), std::memory_order_relaxed);
    return true;
}

bool check_fs_stages_warm(void* com_device, std::span<const GraphicsPipelineDesc> descs, bool check_qsm) {
    auto* dev = static_cast<XsDevice*>(com_device);
    if (!dev || !dev->ctx || !dev->ctx->supports_gpl() || runtime_config().prewarm_used_pipelines || descs.empty())
        return false;
    PipelineBinaryStore* store = dev->ctx->binary_store();
    if (!store)
        return false;
    ensure_store_active_epoch(dev);
    const bool vrs = dev->ctx->vrs();
    std::vector<uint8_t> bytes;
    uint32_t hits = 0;
    for (const GraphicsPipelineDesc& desc : descs) {
        if (!desc.ps.present() || is_program_passed_over(desc.ps.hash_fnv1a))
            return false;
        GplCache::FsKey fsk = make_fs_key(desc);
        {
            const auto keys = fs_aliases(fsk, vrs);
            FsSidecar sc;
            if (!keys.warm_sidecar(*store, bytes) || !decode_fs_sidecar(bytes, sc) ||
                !reinstall_literal_samplers(dev, sc.samplers))
                return false;
            guard_sw_bvh_fallback_under_elision(dev->ctx, sc.sw_bvh_fallback, fsk.ps_hash, sc.program_id, "PS");
            ++hits;
        }
        if (check_qsm) {
            fsk.quad_sample_mask = true;
            const auto qkeys = fs_aliases(fsk, vrs);
            FsSidecar qsc;
            if (!qkeys.warm_sidecar(*store, bytes) || !decode_fs_sidecar(bytes, qsc) || !qsc.has_input_words ||
                !reinstall_literal_samplers(dev, qsc.samplers))
                return false;
            guard_sw_bvh_fallback_under_elision(dev->ctx, qsc.sw_bvh_fallback, fsk.ps_hash, qsc.program_id, "PS");
            ++hits;
        }
    }
    ensure_gpl_cache(dev).binary_hits.fetch_add(hits, std::memory_order_relaxed);
    return true;
}

} // namespace host::gfx
