#include "gfx/d3d12_pipelines_internal.h"

namespace host::gfx {
namespace pipeline_detail {

namespace {

std::atomic<bool> g_batched_cs_sync_compile_for_test{false};
std::atomic<bool> g_batched_ms_sync_compile_for_test{false};

// Claim-only helper for a startup-prewarmed batched compute variant restored by start_compute_prewarm() from
// compute_used.bin. Waits if the prewarm worker is currently restoring this key; validates sidecar invariants against
// the generic PipelineEntry and destroys on mismatch.
VkPipeline try_claim_prewarmed_batched_compute(XsDevice* dev, const PipelineEntry& e, StoreKey cs_skey) {
    GplCache::PrewarmedCompute pw{};
    if (!try_claim_prewarmed(dev, cs_skey, pw, /*wait_if_in_flight=*/true))
        return VK_NULL_HANDLE;
    if (pw.launch != LaunchLayout::RootRegisters || pw.native_abi != e.native_abi || pw.reads_thread_counts ||
        pw.wave_groups != e.wave_groups || pw.console_group[0] != e.console_group[0] ||
        pw.console_group[1] != e.console_group[1] || pw.console_group[2] != e.console_group[2]) {
        if (pw.pipeline != VK_NULL_HANDLE)
            vkDestroyPipeline(dev->ctx->device(), pw.pipeline, nullptr);
        return VK_NULL_HANDLE;
    }
    guard_sw_bvh_fallback_under_elision(dev->ctx, pw.sw_bvh_fallback, e.program_hash, pw.program_id, "CS");
    remember_fault_program(pw.program_id, e.program_hash);
    return pw.pipeline;
}

// Restore-only helper for a warm batched compute variant in PipelineBinaryStore. Never reads `e.batched_cs_bytes`
// and never translates or cold-compiles; returns VK_NULL_HANDLE on miss or driver restore failure.
VkPipeline try_restore_batched_compute_from_alias(XsDevice* dev, const PipelineEntry& e, PipelineBinaryStore* store,
                                                  const PipelineAliases& cs_keys) {
    if (!store)
        return VK_NULL_HANDLE;
    if (!store->contains_alias(cs_keys.active) &&
        (cs_keys.active == cs_keys.reusable || !store->ensure_alias(cs_keys.active, cs_keys.reusable)))
        return VK_NULL_HANDLE;
    std::vector<uint8_t> sc_bytes;
    std::vector<PipelineBinaryBlob> blobs;
    ComputeSidecar sc;
    if (!store->lookup_alias(cs_keys.active, sc_bytes, blobs) || !decode_compute_sidecar(sc_bytes, sc))
        return VK_NULL_HANDLE;
    if (sc.launch != LaunchLayout::RootRegisters || sc.native_abi != e.native_abi || sc.reads_thread_counts ||
        sc.wave_groups != e.wave_groups || sc.console_group[0] != e.console_group[0] ||
        sc.console_group[1] != e.console_group[1] || sc.console_group[2] != e.console_group[2] ||
        !reinstall_literal_samplers(dev, sc.samplers))
        return VK_NULL_HANDLE;
    guard_sw_bvh_fallback_under_elision(dev->ctx, sc.sw_bvh_fallback, e.program_hash, sc.program_id, "CS");
    ComputeBinaryRestoreDesc rdesc{sc.full_subgroups, sc.required_subgroup_size, &sc.specialisation};
    rdesc.native_v1 = sc.native_abi;
    std::string fail_why;
    const VkPipeline restored = dev->ctx->restore_heap_compute_pipeline(rdesc, blobs, fail_why);
    if (restored != VK_NULL_HANDLE)
        remember_fault_program(sc.program_id, e.program_hash);
    return restored;
}

VkPipeline try_lookup_family_batched_pipeline(XsDevice* dev, uint64_t family_id) {
    if (!family_id || !dev || !dev->gpl_cache)
        return VK_NULL_HANDLE;
    std::lock_guard<std::mutex> lk(dev->gpl_cache->family_batched_mu);
    const auto it = dev->gpl_cache->family_batched_pipelines.find(family_id);
    return it != dev->gpl_cache->family_batched_pipelines.end() ? it->second : VK_NULL_HANDLE;
}

void publish_batched_compute_pipeline(XsDevice* dev, PipelineEntry& e, VkPipeline pipe) {
    if (!pipe)
        return;
    if (e.batched_family_id != 0 && dev && dev->gpl_cache) {
        VkPipeline dup = VK_NULL_HANDLE;
        {
            std::lock_guard<std::mutex> lk(dev->gpl_cache->family_batched_mu);
            auto [it, inserted] = dev->gpl_cache->family_batched_pipelines.emplace(e.batched_family_id, pipe);
            if (!inserted) {
                dup = pipe;
                pipe = it->second;
            }
        }
        if (dup != VK_NULL_HANDLE)
            vkDestroyPipeline(dev->ctx->device(), dup, nullptr);
        e.batched_cs_family_owned.store(true, std::memory_order_release);
    }
    e.batched_cs_pipeline.store(pipe, std::memory_order_release);
}

void build_batched_compute_pipeline_for_entry(XsDevice* dev, PipelineEntry& e) {
    if (!dev || !dev->ctx || !dev->ctx->instance_compute_runs_enabled())
        return;
    std::call_once(e.batched_cs_once, [&] {
        struct ResolveGuard {
            PipelineEntry& entry;
            int uncaught = std::uncaught_exceptions();
            ~ResolveGuard() {
                if (std::uncaught_exceptions() == uncaught)
                    entry.batched_cs_resolved.store(true, std::memory_order_release);
            }
        } resolve_guard{e};

        auto release_cs_bytes = [&] { e.batched_cs_bytes.reset(); };
        if (e.batched_cs_resolved.load(std::memory_order_acquire)) {
            release_cs_bytes();
            return;
        }
        if (!e.pipeline || e.launch != LaunchLayout::RootRegisters || e.reads_thread_counts) {
            release_cs_bytes();
            return;
        }
        const uint64_t prog_hash = e.program_hash;
        const DiagConfig& diag = dev->ctx->config().diag;
        if (__builtin_expect(is_program_passed_over(prog_hash) ||
                                 (diag.shader_is_overridden(prog_hash) && !diag.shader_has_batched_override(prog_hash)),
                             0)) {
            release_cs_bytes();
            return;
        }
        if (const VkPipeline shared = try_lookup_family_batched_pipeline(dev, e.batched_family_id)) {
            e.batched_cs_family_owned.store(true, std::memory_order_release);
            e.batched_cs_pipeline.store(shared, std::memory_order_release);
            release_cs_bytes();
            return;
        }
        const uint64_t prog_size = e.cs_size;
        PipelineBinaryStore* store = dev->ctx->binary_store();
        const StoreKey cs_skey = store_key_compute_batched(prog_hash, prog_size);
        const auto cs_keys = compute_aliases(cs_skey, prog_hash, /*batched=*/true);
        if (store) {
            if (const VkPipeline prewarmed = try_claim_prewarmed_batched_compute(dev, e, cs_skey)) {
                publish_batched_compute_pipeline(dev, e, prewarmed);
                dev->ctx->record_compute_instancing_variant();
                record_compute_manifest(dev, cs_skey);
                release_cs_bytes();
                return;
            }
            if (const VkPipeline restored = try_restore_batched_compute_from_alias(dev, e, store, cs_keys)) {
                publish_batched_compute_pipeline(dev, e, restored);
                dev->ctx->record_compute_instancing_variant();
                if (dev->gpl_cache)
                    ++dev->gpl_cache->binary_hits;
                record_compute_manifest(dev, cs_skey);
                release_cs_bytes();
                return;
            }
        }
        std::vector<RecordedLiteralSampler> recorded_samplers;
        ProgramTranslation t;
        TranslationContext tc = make_translation_context(dev, store ? &recorded_samplers : nullptr);
        tc.batched_compute_dispatch = true;
        const void* cs_ptr = e.batched_cs_bytes ? e.batched_cs_bytes->data() : nullptr;
        if (!find_translation(prog_hash, cs_ptr, prog_size, tc, t) || t.launch != LaunchLayout::RootRegisters ||
            t.native_abi != e.native_abi || t.reads_thread_counts || t.wave_groups != e.wave_groups ||
            t.console_group[0] != e.console_group[0] || t.console_group[1] != e.console_group[1] ||
            t.console_group[2] != e.console_group[2]) {
            release_cs_bytes();
            return;
        }
        guard_sw_bvh_fallback_under_elision(dev->ctx, t.sw_bvh_fallback, prog_hash, t.program_id, "CS");
        StoreKey cs_ckey{};
        if (store) {
            cs_ckey = content_key_compute(t, recorded_samplers);
            std::vector<uint8_t> sc_bytes;
            std::vector<PipelineBinaryBlob> blobs;
            ComputeSidecar sc;
            if (store->lookup(cs_ckey, sc_bytes, blobs) && decode_compute_sidecar(sc_bytes, sc) &&
                sc.launch == LaunchLayout::RootRegisters && sc.native_abi == t.native_abi && !sc.reads_thread_counts &&
                sc.wave_groups == e.wave_groups && reinstall_literal_samplers(dev, sc.samplers)) {
                ComputeBinaryRestoreDesc rdesc{sc.full_subgroups, sc.required_subgroup_size, &sc.specialisation};
                rdesc.native_v1 = sc.native_abi;
                std::string fail_why;
                if (const VkPipeline restored = dev->ctx->restore_heap_compute_pipeline(rdesc, blobs, fail_why)) {
                    remember_fault_program(t.program_id, prog_hash);
                    (void)cs_keys.put(*store, cs_ckey);
                    publish_batched_compute_pipeline(dev, e, restored);
                    dev->ctx->record_compute_instancing_variant();
                    if (dev->gpl_cache)
                        ++dev->gpl_cache->binary_hits;
                    record_compute_manifest(dev, cs_skey);
                    release_cs_bytes();
                    return;
                }
            }
        }
        std::string why;
        std::vector<PipelineBinaryBlob> captured;
        const std::string batched_id = e.identity + " [batched-cs]";
        const VkPipeline pipe = dev->ctx->create_heap_compute_pipeline(t, why, dev->vk_cache, batched_id, nullptr,
                                                                       store ? &captured : nullptr);
        if (pipe != VK_NULL_HANDLE) {
            remember_fault_program(t.program_id, prog_hash);
            if (store) {
                if (dev->gpl_cache)
                    ++dev->gpl_cache->binary_misses;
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
                    if (store->put(cs_ckey, sw.data(), sw.size(), captured, false))
                        (void)cs_keys.put(*store, cs_ckey);
                }
            }
            publish_batched_compute_pipeline(dev, e, pipe);
            dev->ctx->record_compute_instancing_variant();
            record_compute_manifest(dev, cs_skey);
        }
        release_cs_bytes();
    });
}

void enqueue_batched_compute_prepare(XsDevice* dev, std::shared_ptr<PipelineEntry> entry) {
    if (!dev || !dev->gpl_cache || !entry)
        return;
    GplCache& gpl = *dev->gpl_cache;
    const StoreKey bkey = store_key_compute_batched(entry->program_hash, entry->cs_size);
    const PipelineJobKey jkey{bkey.lo, bkey.hi, PipelineJobKind::BatchedCompute};
    const uint64_t tag = entry->program_hash;
    std::string label = entry->identity;
    gpl.scheduler.submit(
        jkey, PipelineJobPriority::Upgrade,
        [dev, entry = std::move(entry)]() -> PipelineJobOutcome {
            build_batched_compute_pipeline_for_entry(dev, *entry);
            return PipelineJobOutcome::Done;
        },
        tag, std::move(label));
}

// Restore-only helper for a warm batched mesh PR library in PipelineBinaryStore.
VkPipeline try_restore_batched_mesh_pr_from_alias(XsDevice* dev, const GplCache::PrKey& prk, PipelineBinaryStore* store,
                                                  const PipelineAliases& pr_keys) {
    if (!store)
        return VK_NULL_HANDLE;
    if (!store->contains_alias(pr_keys.active) &&
        (pr_keys.active == pr_keys.reusable || !store->ensure_alias(pr_keys.active, pr_keys.reusable)))
        return VK_NULL_HANDLE;
    std::vector<uint8_t> sc_bytes;
    std::vector<PipelineBinaryBlob> blobs;
    PrSidecar sc;
    if (!store->lookup_alias(pr_keys.active, sc_bytes, blobs) || !decode_pr_sidecar(sc_bytes, sc))
        return VK_NULL_HANDLE;
    if (sc.stages.size() != 1u || sc.stages[0].stage != VK_SHADER_STAGE_MESH_BIT_EXT || !sc.stages[0].native_v1 ||
        !reinstall_literal_samplers(dev, sc.samplers))
        return VK_NULL_HANDLE;
    guard_sw_bvh_fallback_under_elision(dev->ctx, sc.sw_bvh_fallback, prk.main_hash, sc.stages[0].program_id, "PR");
    GplPreRasterDesc rprd{};
    rprd.polygon_mode = prk.polygon_mode;
    rprd.depth_clamp_enable = prk.depth_clamp;
    rprd.conservative_raster = prk.conservative_raster;
    rprd.patch_control_points = prk.patch_control_points;
    rprd.stage_count = 1u;
    rprd.stages[0] = {sc.stages[0].stage,
                      nullptr,
                      &sc.stages[0].specialisation,
                      sc.stages[0].full_subgroups,
                      sc.stages[0].required_subgroup_size,
                      true};
    std::string fail_why;
    const VkPipeline restored = dev->ctx->restore_gpl_pre_raster(rprd, blobs, fail_why);
    if (restored != VK_NULL_HANDLE)
        remember_fault_program(sc.stages[0].program_id, sc.stages[0].program_hash);
    return restored;
}

// Restore-only helper for a warm batched mesh FS library in PipelineBinaryStore.
VkPipeline try_restore_batched_mesh_fs_from_alias(XsDevice* dev, const GplCache::FsKey& fsk, float min_sample_shading,
                                                  PipelineBinaryStore* store, const PipelineAliases& fs_keys) {
    if (!store || !fsk.has_ps)
        return VK_NULL_HANDLE;
    if (!store->contains_alias(fs_keys.active) &&
        (fs_keys.active == fs_keys.reusable || !store->ensure_alias(fs_keys.active, fs_keys.reusable)))
        return VK_NULL_HANDLE;
    std::vector<uint8_t> sc_bytes;
    std::vector<PipelineBinaryBlob> blobs;
    FsSidecar sc;
    if (!store->lookup_alias(fs_keys.active, sc_bytes, blobs) || !decode_fs_sidecar(sc_bytes, sc))
        return VK_NULL_HANDLE;
    if (!sc.native_abi || !reinstall_literal_samplers(dev, sc.samplers))
        return VK_NULL_HANDLE;
    guard_sw_bvh_fallback_under_elision(dev->ctx, sc.sw_bvh_fallback, fsk.ps_hash, sc.program_id, "PS");
    GplFragmentShaderDesc rfsd{};
    rfsd.has_stage = true;
    rfsd.samples = fsk.samples;
    rfsd.sample_shading = fsk.sample_shading;
    rfsd.min_sample_shading = min_sample_shading;
    rfsd.stage = {VK_SHADER_STAGE_FRAGMENT_BIT, nullptr, &sc.specialisation, false, 0, true};
    std::string fail_why;
    const VkPipeline restored = dev->ctx->restore_gpl_fragment_shader(rfsd, blobs, fail_why);
    if (restored != VK_NULL_HANDLE)
        remember_fault_program(sc.program_id, fsk.ps_hash);
    return restored;
}

bool batched_mesh_overrides_eligible(const DiagConfig& diag, bool has_ps, uint64_t ms_hash, uint64_t ps_hash) noexcept {
    const bool ms_ok = !diag.shader_is_overridden(ms_hash) || diag.shader_has_batched_override(ms_hash);
    const bool ps_ok = !has_ps || !diag.shader_is_overridden(ps_hash) || diag.shader_has_batched_override(ps_hash);
    return ms_ok && ps_ok;
}

void build_batched_mesh_pipeline_for_entry(XsDevice* dev, PipelineEntry& e) {
    if (!dev || !dev->ctx)
        return;
    std::call_once(e.batched_ms_once, [&] {
        struct ResolveGuard {
            PipelineEntry& entry;
            int uncaught = std::uncaught_exceptions();
            ~ResolveGuard() {
                if (std::uncaught_exceptions() == uncaught)
                    entry.batched_ms_resolved.store(true, std::memory_order_release);
            }
        } resolve_guard{e};

        if (e.batched_ms_resolved.load(std::memory_order_acquire))
            return;
        if (!e.pipeline || !e.mesh || !e.quad_mask_info)
            return;
        const auto info = e.quad_mask_info;
        const uint64_t ms_hash = e.stage_hash[0];
        const uint64_t ps_hash = e.has_ps ? e.stage_hash[1] : 0u;
        const DiagConfig& diag = dev->ctx->config().diag;
        if (__builtin_expect(is_program_passed_over(ms_hash) || (e.has_ps && is_program_passed_over(ps_hash)) ||
                                 !batched_mesh_overrides_eligible(diag, e.has_ps, ms_hash, ps_hash),
                             0))
            return;

        if (info->is_gpl && dev->gpl_cache) {
            GplCache& gpl = *dev->gpl_cache;
            if (!info->fs_slot || !info->fo_lib)
                return;
            if (!e.has_ps) {
                if (info->fs_slot->deferred)
                    ensure_fs_lib(dev, *info->fs_slot);
                if (!info->fs_slot->lib)
                    return;
            }
            GplCache::PrKey prk = info->base_prk;
            prk.batched = true;
            prk.prune_outputs = false;
            prk.live_outputs = {};
            prk.root_image_classes.clear();
            prk.root_buffer_meta.clear();
            prk.root_image_meta.clear();
            prk.user_data_consts.clear();
            auto pr_slot = gpl.pr.get_or_add(prk);
            std::call_once(pr_slot->built, [&] {
                PipelineBinaryStore* store = dev->ctx->binary_store();
                const StoreKey pr_skey = store_key_pr(prk);
                const auto pr_keys = pr_aliases(prk, dev->ctx->vrs());
                pr_slot->store_key = pr_skey;
                pr_slot->prk = prk;
                if (store) {
                    if (const VkPipeline restored = try_restore_batched_mesh_pr_from_alias(dev, prk, store, pr_keys)) {
                        pr_slot->lib = restored;
                        pr_slot->in_cache.store(true, std::memory_order_release);
                        pr_slot->persisted = true;
                        pr_slot->lib_ready.store(true, std::memory_order_release);
                        ++gpl.pr_built;
                        ++gpl.binary_hits;
                        return;
                    }
                }
                const void* ms_ptr = info->ms_bytes ? info->ms_bytes->data()
                                                    : (info->non_gpl_desc && !info->non_gpl_desc->stage_bytes[5].empty()
                                                           ? info->non_gpl_desc->stage_bytes[5].data()
                                                           : nullptr);
                std::vector<RecordedLiteralSampler> recorded_samplers;
                TranslationContext tc = make_translation_context(dev, store ? &recorded_samplers : nullptr);
                configure_stage_translation(tc, ProgramStage::Mesh, 0, false);
                tc.batched_compute_dispatch = true;
                ProgramTranslation t;
                if (!find_translation(prk.main_hash, ms_ptr, prk.main_size, tc, t) || t.stage != ProgramStage::Mesh ||
                    !t.native_abi || t.launch != LaunchLayout::RootRegisters)
                    return;
                if (!mesh_limits_refusal(t, dev->ctx->mesh_limits()).empty())
                    return;
                guard_sw_bvh_fallback_under_elision(dev->ctx, t.sw_bvh_fallback, prk.main_hash, t.program_id, "PR");
                GplPreRasterDesc prd{};
                prd.polygon_mode = prk.polygon_mode;
                prd.depth_clamp_enable = prk.depth_clamp;
                prd.conservative_raster = prk.conservative_raster;
                prd.patch_control_points = prk.patch_control_points;
                prd.stage_count = 1u;
                prd.stages[0] = {VK_SHADER_STAGE_MESH_BIT_EXT, &t.spirv, &t.specialisation, t.full_subgroups,
                                 t.required_subgroup_size,     true};
                StoreKey pr_ckey{};
                if (store) {
                    pr_ckey = content_key_pr(prk, prd, t.root_key, {}, recorded_samplers, dev->ctx->vrs());
                    std::vector<uint8_t> sc_bytes;
                    std::vector<PipelineBinaryBlob> blobs;
                    PrSidecar sc;
                    if (store->lookup(pr_ckey, sc_bytes, blobs) && decode_pr_sidecar(sc_bytes, sc) &&
                        sc.stages.size() == 1u && sc.stages[0].native_v1 &&
                        reinstall_literal_samplers(dev, sc.samplers)) {
                        GplPreRasterDesc rprd = prd;
                        rprd.stages[0].spirv = nullptr;
                        rprd.stages[0].specialisation = &sc.stages[0].specialisation;
                        std::string fail_why;
                        if (const VkPipeline restored = dev->ctx->restore_gpl_pre_raster(rprd, blobs, fail_why)) {
                            remember_fault_program(t.program_id, prk.main_hash);
                            pr_slot->lib = restored;
                            pr_slot->root_key = t.root_key;
                            pr_slot->in_cache.store(true, std::memory_order_release);
                            pr_slot->persisted = pr_keys.put(*store, pr_ckey);
                            pr_slot->lib_ready.store(true, std::memory_order_release);
                            ++gpl.pr_built;
                            ++gpl.binary_hits;
                            return;
                        }
                    }
                }
                std::string why;
                std::vector<PipelineBinaryBlob> captured;
                const std::string cname = e.identity + " [batched-ms]";
                pr_slot->lib = dev->ctx->create_gpl_pre_raster(prd, why, dev->vk_cache, nullptr, cname,
                                                               store ? &captured : nullptr);
                if (!pr_slot->lib)
                    return;
                remember_fault_program(t.program_id, prk.main_hash);
                pr_slot->root_key = t.root_key;
                if (store) {
                    ++gpl.binary_misses;
                    if (!captured.empty()) {
                        PrSidecar sc_out{};
                        sc_out.root_key = t.root_key;
                        sc_out.samplers = std::move(recorded_samplers);
                        sc_out.rt_use = spirv_uses_ray_query(t.spirv);
                        sc_out.sw_bvh_fallback = t.sw_bvh_fallback;
                        sc_out.all_addresses_from_descriptors = t.all_addresses_from_descriptors;
                        sc_out.stages.push_back({VK_SHADER_STAGE_MESH_BIT_EXT, t.full_subgroups,
                                                 t.required_subgroup_size, t.program_id, prk.main_hash,
                                                 t.specialisation, true});
                        SidecarWriter sw;
                        encode_pr_sidecar(sc_out, sw);
                        if (store->put(pr_ckey, sw.data(), sw.size(), captured, false))
                            pr_slot->persisted = pr_keys.put(*store, pr_ckey);
                    }
                } else {
                    pr_slot->persisted = true;
                }
                pr_slot->lib_ready.store(true, std::memory_order_release);
                ++gpl.pr_built;
            });
            if (!pr_slot->lib)
                return;

            VkPipeline fs_lib = info->fs_slot->lib;
            if (e.has_ps) {
                GplCache::FsKey fsk = info->base_fsk;
                fsk.batched = true;
                fsk.quad_sample_mask = false;
                fsk.root_image_classes.clear();
                fsk.root_buffer_meta.clear();
                fsk.root_image_meta.clear();
                fsk.user_data_consts.clear();
                auto fs_slot = gpl.fs.get_or_add(fsk);
                std::call_once(fs_slot->built, [&] {
                    PipelineBinaryStore* store = dev->ctx->binary_store();
                    const StoreKey fs_skey = store_key_fs(fsk);
                    const auto fs_keys = fs_aliases(fsk, dev->ctx->vrs());
                    fs_slot->store_key = fs_skey;
                    fs_slot->alias_key = fs_keys.active;
                    fs_slot->fsk = fsk;
                    fs_slot->min_sample_shading = info->min_sample_shading;
                    if (store) {
                        if (const VkPipeline restored = try_restore_batched_mesh_fs_from_alias(
                                dev, fsk, info->min_sample_shading, store, fs_keys)) {
                            fs_slot->lib = restored;
                            fs_slot->in_cache.store(true, std::memory_order_release);
                            fs_slot->persisted = true;
                            fs_slot->lib_ready.store(true, std::memory_order_release);
                            ++gpl.fs_built;
                            ++gpl.binary_hits;
                            return;
                        }
                    }
                    const void* ps_ptr = info->ps_bytes
                                             ? info->ps_bytes->data()
                                             : (info->non_gpl_desc && !info->non_gpl_desc->stage_bytes[4].empty()
                                                    ? info->non_gpl_desc->stage_bytes[4].data()
                                                    : nullptr);
                    const uint64_t ps_sz = info->ps_bytes ? info->ps_bytes->size() : fsk.ps_size;
                    std::vector<RecordedLiteralSampler> recorded_samplers;
                    TranslationContext tc = make_translation_context(dev, store ? &recorded_samplers : nullptr);
                    tc.stage = ProgramStage::Pixel;
                    tc.dual_src_blend = fsk.dual_src_blend;
                    tc.full_precision_rt_mask = fsk.full_precision_rt_mask;
                    tc.batched_compute_dispatch = true;
                    ProgramTranslation tps;
                    if (!find_translation(fsk.ps_hash, ps_ptr, ps_sz, tc, tps) || tps.stage != ProgramStage::Pixel ||
                        !tps.native_abi || tps.launch != LaunchLayout::RootRegisters)
                        return;
                    if ((tps.needs_uniform_control_flow && !dev->ctx->supports_uniform_control_flow()) ||
                        (tps.needs_image_int64_atomics && !dev->ctx->supports_image_int64_atomics()))
                        return;
                    guard_sw_bvh_fallback_under_elision(dev->ctx, tps.sw_bvh_fallback, fsk.ps_hash, tps.program_id,
                                                        "PS");
                    GplFragmentShaderDesc fsd{};
                    fsd.has_stage = true;
                    fsd.samples = fsk.samples;
                    fsd.sample_shading = fsk.sample_shading;
                    fsd.min_sample_shading = info->min_sample_shading;
                    fsd.stage = {VK_SHADER_STAGE_FRAGMENT_BIT, &tps.spirv, &tps.specialisation, false,
                                 graphics_required_subgroup(ProgramStage::Pixel, tps), true};
                    const PipelineRtUse fs_rt_use = spirv_uses_ray_query(tps.spirv);
                    StoreKey fs_ckey{};
                    if (store) {
                        fs_ckey = content_key_fs(fsk, tps, recorded_samplers, dev->ctx->vrs());
                        std::vector<uint8_t> sc_bytes;
                        std::vector<PipelineBinaryBlob> blobs;
                        FsSidecar sc;
                        if (store->lookup(fs_ckey, sc_bytes, blobs) && decode_fs_sidecar(sc_bytes, sc) &&
                            sc.native_abi && reinstall_literal_samplers(dev, sc.samplers)) {
                            GplFragmentShaderDesc rfsd = fsd;
                            rfsd.stage = {VK_SHADER_STAGE_FRAGMENT_BIT, nullptr, &sc.specialisation, false, 0, true};
                            std::string fail_why;
                            if (const VkPipeline restored =
                                    dev->ctx->restore_gpl_fragment_shader(rfsd, blobs, fail_why)) {
                                remember_fault_program(tps.program_id, fsk.ps_hash);
                                fs_slot->lib = restored;
                                fs_slot->rt_use.store(fs_rt_use, std::memory_order_release);
                                fs_slot->in_cache.store(true, std::memory_order_release);
                                fs_slot->persisted = fs_keys.put(*store, fs_ckey);
                                fs_slot->lib_ready.store(true, std::memory_order_release);
                                ++gpl.fs_built;
                                ++gpl.binary_hits;
                                return;
                            }
                        }
                    }
                    std::string why;
                    std::vector<PipelineBinaryBlob> captured;
                    const std::string cname = e.identity + " [batched-ms-ps]";
                    fs_slot->lib = dev->ctx->create_gpl_fragment_shader(fsd, why, dev->vk_cache, nullptr, cname,
                                                                        store ? &captured : nullptr);
                    if (!fs_slot->lib)
                        return;
                    remember_fault_program(tps.program_id, fsk.ps_hash);
                    fs_slot->rt_use.store(fs_rt_use, std::memory_order_release);
                    if (store) {
                        ++gpl.binary_misses;
                        if (!captured.empty()) {
                            const FsSidecar sc_out =
                                fs_sidecar_of(tps, std::move(recorded_samplers), {}, {}, fs_rt_use, false);
                            SidecarWriter sw;
                            encode_fs_sidecar(sc_out, sw);
                            if (store->put(fs_ckey, sw.data(), sw.size(), captured, false))
                                fs_slot->persisted = fs_keys.put(*store, fs_ckey);
                        }
                    } else {
                        fs_slot->persisted = true;
                    }
                    fs_slot->lib_ready.store(true, std::memory_order_release);
                    ++gpl.fs_built;
                });
                if (!fs_slot->lib)
                    return;
                fs_lib = fs_slot->lib;
            }
            VkPipeline libs[3] = {pr_slot->lib, fs_lib, info->fo_lib};
            std::string lwhy;
            if (const VkPipeline pipe = dev->ctx->link_gpl_pipeline(libs, 3, lwhy)) {
                e.batched_ms_pipeline.store(pipe, std::memory_order_release);
                dev->ctx->record_multi_draw_mesh_variant();
            }
            return;
        }

        // Non-GPL fallback (e.g. llvmpipe): compile monolithic batched mesh (+ optional pixel) graphics pipeline.
        if (!info->non_gpl_desc)
            return;
        const GraphicsPipelineDesc& desc = info->non_gpl_desc->desc;
        if (!desc.ms.present())
            return;
        TranslationContext tc = make_translation_context(dev);
        configure_stage_translation(tc, ProgramStage::Mesh, 0, false);
        tc.batched_compute_dispatch = true;
        ProgramTranslation t;
        if (!find_translation(desc.ms.hash_fnv1a, desc.ms.guest_ptr, desc.ms.size_bytes, tc, t) ||
            t.stage != ProgramStage::Mesh || !t.native_abi || t.launch != LaunchLayout::RootRegisters)
            return;
        if (!mesh_limits_refusal(t, dev->ctx->mesh_limits()).empty())
            return;
        ProgramTranslation tps;
        if (desc.ps.present()) {
            TranslationContext ptc = make_translation_context(dev);
            ptc.stage = ProgramStage::Pixel;
            ptc.dual_src_blend = blends_dual_source(desc);
            ptc.full_precision_rt_mask = full_precision_rt_mask(desc);
            ptc.batched_compute_dispatch = true;
            if (!find_translation(desc.ps.hash_fnv1a, desc.ps.guest_ptr, desc.ps.size_bytes, ptc, tps) ||
                tps.stage != ProgramStage::Pixel || !tps.native_abi || tps.launch != LaunchLayout::RootRegisters)
                return;
            if ((tps.needs_uniform_control_flow && !dev->ctx->supports_uniform_control_flow()) ||
                (tps.needs_image_int64_atomics && !dev->ctx->supports_image_int64_atomics()))
                return;
        }
        HeapGraphicsPipeline gp{};
        gp.mesh = true;
        gp.desc = &desc;
        gp.topology = info->non_gpl_desc->vi_topology;
        gp.stage_count = 1u;
        gp.stages[0] = {VK_SHADER_STAGE_MESH_BIT_EXT, &t.spirv, &t.specialisation, t.full_subgroups,
                        t.required_subgroup_size,     true};
        if (desc.ps.present()) {
            gp.stages[1] = {VK_SHADER_STAGE_FRAGMENT_BIT, &tps.spirv, &tps.specialisation, false,
                            graphics_required_subgroup(ProgramStage::Pixel, tps), true};
            gp.stage_count = 2u;
        }
        std::string why;
        const std::string cname = e.identity + (desc.ps.present() ? " [batched-ms-ps]" : " [batched-ms]");
        if (const VkPipeline pipe = dev->ctx->create_heap_graphics_pipeline(gp, why, dev->vk_cache, nullptr, cname)) {
            e.batched_ms_pipeline.store(pipe, std::memory_order_release);
            dev->ctx->record_multi_draw_mesh_variant();
        }
    });
}

void enqueue_batched_mesh_prepare(XsDevice* dev, std::shared_ptr<PipelineEntry> entry) {
    if (!dev || !dev->gpl_cache || !entry)
        return;
    GplCache& gpl = *dev->gpl_cache;
    const PipelineJobKey jkey{entry->hash, entry->stage_hash[0], PipelineJobKind::BatchedMesh};
    const uint64_t tag = entry->stage_hash[0];
    std::string label = entry->identity;
    gpl.scheduler.submit(
        jkey, PipelineJobPriority::Upgrade,
        [dev, entry = std::move(entry)]() -> PipelineJobOutcome {
            build_batched_mesh_pipeline_for_entry(dev, *entry);
            return PipelineJobOutcome::Done;
        },
        tag, std::move(label));
}

} // namespace

QsmFsBuildOutcome build_or_restore_qsm_fs(XsDevice* dev, const GplCache::FsKey& fsk, const void* ps_ptr, uint64_t ps_sz,
                                          float min_sample_shading, const std::string& qsm_id, bool try_prewarm,
                                          bool keep_lib) {
    QsmFsBuildOutcome out{};
    if (!dev || !dev->ctx || (!fsk.has_ps && !fsk.quad_sample_mask)) {
        out.refusal = "quad_sample_mask FS build requires a device and pixel shader or depth-only QSM key";
        return out;
    }
    if (fsk.has_ps && __builtin_expect(is_program_passed_over(fsk.ps_hash), 0)) {
        out.refusal = kPassOverRefusalMessage;
        return out;
    }
    GplCache& gpl = ensure_gpl_cache(dev);
    PipelineBinaryStore* store = dev->ctx->binary_store();
    const StoreKey fs_skey = store_key_fs(fsk);
    const auto fs_keys = fs_aliases(fsk, dev->ctx->vrs());

    GplFragmentShaderDesc fsd{};
    fsd.has_stage = true;
    fsd.descriptor_free = !fsk.has_ps;
    fsd.samples = fsk.samples;
    fsd.sample_shading = fsk.sample_shading;
    fsd.min_sample_shading = min_sample_shading;

    bool replace = false;
    if (store) {
        if (try_prewarm) {
            GplCache::PrewarmedFs pw{};
            if (try_claim_prewarmed_fs(dev, fs_skey, fs_keys.active, pw, /*wait_if_in_flight=*/true)) {
                ScopedVkPipeline warmed{dev->ctx->device(), pw.lib};
                // If the stage manifest was missing, the prewarmer could not identify the helper. Restore its
                // binary below with the ABI policy from the actual FS key.
                if (pw.descriptor_free == fsd.descriptor_free) {
                    if (fsk.has_ps) {
                        guard_sw_bvh_fallback_under_elision(dev->ctx, pw.sw_bvh_fallback, fsk.ps_hash, pw.program_id,
                                                            "PS");
                        remember_fault_program(pw.program_id, fsk.ps_hash);
                    }
                    if (keep_lib) {
                        out.lib = warmed.release();
                        ++gpl.fs_built;
                    }
                    out.declared_buffer_slots = std::move(pw.declared_buffer_slots);
                    out.has_input_words = pw.has_input_words || !fsk.has_ps;
                    out.input_words = fsk.has_ps ? pw.input_words : InterfaceWords{};
                    out.rt_use = pw.rt_use;
                    out.all_addresses_from_descriptors = pw.all_addresses_from_descriptors || !fsk.has_ps;
                    out.in_cache = true;
                    out.persisted = true;
                    out.ok = true;
                    return out;
                }
            }
        }
        std::vector<uint8_t> sc_bytes;
        std::vector<PipelineBinaryBlob> blobs;
        FsSidecar sc;
        if (!keep_lib) {
            bool promoted = false;
            const bool offline = !runtime_config().prewarm_used_pipelines;
            if ((offline || fs_keys.active != fs_keys.reusable) && fs_keys.warm_sidecar(*store, sc_bytes, &promoted) &&
                (offline || promoted) && decode_fs_sidecar(sc_bytes, sc) && sc.has_input_words &&
                reinstall_literal_samplers(dev, sc.samplers)) {
                if (fsk.has_ps)
                    guard_sw_bvh_fallback_under_elision(dev->ctx, sc.sw_bvh_fallback, fsk.ps_hash, sc.program_id, "PS");
                out.ok = out.persisted = out.in_cache = true;
                ++gpl.binary_hits;
                return out;
            }
        }
        bool alias_present = false;
        if (store->lookup_alias(fs_keys.active, sc_bytes, blobs, &alias_present)) {
            std::string fail_why;
            if (!decode_fs_sidecar(sc_bytes, sc)) {
                fail_why = "sidecar decode failed";
            } else if (!reinstall_literal_samplers(dev, sc.samplers)) {
                fail_why = "literal sampler index mismatch";
            } else {
                fsd.stage = {VK_SHADER_STAGE_FRAGMENT_BIT, nullptr, &sc.specialisation, false, 0};
                fsd.stage.native_v1 = sc.native_abi;
                ScopedVkPipeline restored{dev->ctx->device(),
                                          dev->ctx->restore_gpl_fragment_shader(fsd, blobs, fail_why)};
                if (restored.handle) {
                    if (fsk.has_ps) {
                        guard_sw_bvh_fallback_under_elision(dev->ctx, sc.sw_bvh_fallback, fsk.ps_hash, sc.program_id,
                                                            "PS");
                        remember_fault_program(sc.program_id, fsk.ps_hash);
                    }
                    if (keep_lib) {
                        out.lib = restored.release();
                        ++gpl.fs_built;
                    }
                    out.declared_buffer_slots = std::move(sc.declared_buffer_slots);
                    out.has_input_words = sc.has_input_words || !fsk.has_ps;
                    out.input_words = fsk.has_ps ? sc.input_words : InterfaceWords{};
                    out.rt_use = sc.rt_use;
                    out.all_addresses_from_descriptors = sc.all_addresses_from_descriptors || !fsk.has_ps;
                    out.in_cache = true;
                    out.persisted = true;
                    out.ok = true;
                    ++gpl.binary_hits;
                    return out;
                }
            }
            replace = true;
            record_restore_failure(dev, "GPL QSM FS", qsm_id, fail_why);
        } else if (alias_present) {
            replace = true;
            record_restore_failure(dev, "GPL QSM FS", qsm_id, "dangling or corrupt content record for alias");
        }
    }

    std::vector<RecordedLiteralSampler> recorded_samplers;
    ProgramTranslation tps;
    PipelineRtUse fs_rt_use = PipelineRtUse::NoRt;
    bool all_addrs = true;
    if (fsk.has_ps) {
        TranslationContext tc = make_translation_context(dev, store ? &recorded_samplers : nullptr);
        tc.stage = ProgramStage::Pixel;
        tc.dual_src_blend = fsk.dual_src_blend;
        tc.full_precision_rt_mask = fsk.full_precision_rt_mask;
        tc.quad_sample_mask = true;
        if (!find_translation(fsk.ps_hash, ps_ptr, ps_sz, tc, tps) || tps.stage != ProgramStage::Pixel) {
            out.refusal = tps.refusal.empty() ? "no translated pixel shader for quad_sample_mask" : tps.refusal;
            return out;
        }
        if (tps.needs_uniform_control_flow && !dev->ctx->supports_uniform_control_flow()) {
            out.refusal = "needs VK_KHR_shader_subgroup_uniform_control_flow";
            return out;
        }
        if (tps.needs_image_int64_atomics && !dev->ctx->supports_image_int64_atomics()) {
            out.refusal = "needs shaderImageInt64Atomics";
            return out;
        }
        if (tps.launch != LaunchLayout::RootRegisters) {
            out.refusal = "pixel shader reads a root table";
            return out;
        }
        guard_sw_bvh_fallback_under_elision(dev->ctx, tps.sw_bvh_fallback, fsk.ps_hash, tps.program_id, "PS");
        fs_rt_use = spirv_uses_ray_query(tps.spirv);
        all_addrs = tps.all_addresses_from_descriptors;
    } else {
        // Depth-only PSO: attach the cached helper fragment shader that demotes masked pixels before late
        // depth/stencil updates. Persisting it in PipelineBinaryStore avoids play-time compilation on warm runs.
        tps.stage = ProgramStage::Pixel;
        tps.spirv = dev->ctx->quad_sample_mask_helper_spirv();
        tps.input_words = {};
        tps.all_addresses_from_descriptors = true;
    }

    StoreKey fs_ckey{};
    std::optional<ContentBuild> build;
    if (store) {
        fs_ckey = content_key_fs(fsk, tps, recorded_samplers, dev->ctx->vrs());
        build.emplace(gpl, fs_ckey);
        std::vector<uint8_t> sc_bytes;
        std::vector<PipelineBinaryBlob> blobs;
        FsSidecar sc;
        std::string fail_why;
        if (!keep_lib && !runtime_config().prewarm_used_pipelines && store->lookup_sidecar(fs_ckey, sc_bytes) &&
            decode_fs_sidecar(sc_bytes, sc) && reinstall_literal_samplers(dev, sc.samplers)) {
            if (fsk.has_ps)
                remember_fault_program(tps.program_id, fsk.ps_hash);
            upgrade_fs_sidecar_input_words(dev, fs_ckey, sc, tps);
            out.persisted = fs_keys.put(*store, fs_ckey);
            out.declared_buffer_slots = std::move(tps.declared_buffer_slots);
            out.has_input_words = true;
            out.input_words = tps.input_words;
            out.rt_use = fs_rt_use;
            out.all_addresses_from_descriptors = all_addrs;
            out.in_cache = true;
            out.ok = out.persisted;
            if (out.ok)
                ++gpl.binary_hits;
            return out;
        }
        if (store->lookup(fs_ckey, sc_bytes, blobs)) {
            if (!decode_fs_sidecar(sc_bytes, sc)) {
                fail_why = "sidecar decode failed";
            } else if (!reinstall_literal_samplers(dev, sc.samplers)) {
                fail_why = "literal sampler index mismatch";
            } else {
                GplFragmentShaderDesc rfsd = fsd;
                rfsd.stage = {VK_SHADER_STAGE_FRAGMENT_BIT, nullptr, &sc.specialisation, false, 0};
                rfsd.stage.native_v1 = sc.native_abi;
                ScopedVkPipeline restored{dev->ctx->device(),
                                          dev->ctx->restore_gpl_fragment_shader(rfsd, blobs, fail_why)};
                if (restored.handle) {
                    if (fsk.has_ps)
                        remember_fault_program(tps.program_id, fsk.ps_hash);
                    upgrade_fs_sidecar_input_words(dev, fs_ckey, sc, tps);
                    out.persisted = fs_keys.put(*store, fs_ckey);
                    if (keep_lib) {
                        out.lib = restored.release();
                        ++gpl.fs_built;
                    }
                    out.declared_buffer_slots = std::move(tps.declared_buffer_slots);
                    out.has_input_words = true;
                    out.input_words = tps.input_words;
                    out.rt_use = fs_rt_use;
                    out.all_addresses_from_descriptors = all_addrs;
                    out.in_cache = true;
                    out.ok = keep_lib ? (out.lib != VK_NULL_HANDLE) : out.persisted;
                    if (out.ok)
                        ++gpl.binary_hits;
                    return out;
                }
            }
            replace = true;
            record_restore_failure(dev, "GPL QSM FS", qsm_id, fail_why);
        } else if (store->contains(fs_ckey)) {
            replace = true;
            record_restore_failure(dev, "GPL QSM FS", qsm_id, "corrupt content record");
        }
    }

    fsd.stage = {VK_SHADER_STAGE_FRAGMENT_BIT, &tps.spirv, &tps.specialisation, false,
                 graphics_required_subgroup(ProgramStage::Pixel, tps)};

    fsd.stage.native_v1 = tps.native_abi;
    std::string why;
    std::vector<PipelineBinaryBlob> captured;
    ScopedVkPipeline compiled{
        dev->ctx->device(),
        dev->ctx->create_gpl_fragment_shader(fsd, why, dev->vk_cache, nullptr, qsm_id, store ? &captured : nullptr)};
    if (!compiled.handle) {
        out.refusal = why;
        return out;
    }
    if (fsk.has_ps)
        remember_fault_program(tps.program_id, fsk.ps_hash);
    if (store) {
        ++gpl.binary_misses;
        if (!captured.empty()) {
            const FsSidecar sc_out = fs_sidecar_of(tps, std::move(recorded_samplers), {}, {}, fs_rt_use, false);
            SidecarWriter sw;
            encode_fs_sidecar(sc_out, sw);
            if (store->put(fs_ckey, sw.data(), sw.size(), captured, replace))
                out.persisted = fs_keys.put(*store, fs_ckey);
        }
    }
    out.declared_buffer_slots = std::move(tps.declared_buffer_slots);
    out.has_input_words = true;
    out.input_words = tps.input_words;
    out.rt_use = fs_rt_use;
    out.all_addresses_from_descriptors = all_addrs;
    if (keep_lib) {
        out.lib = compiled.release();
        ++gpl.fs_built;
        out.ok = out.lib != VK_NULL_HANDLE;
    } else {
        out.ok = store ? out.persisted : true;
    }
    if (!out.ok && out.refusal.empty())
        out.refusal = "quad_sample_mask FS binary was not persisted";
    return out;
}

} // namespace pipeline_detail

using namespace pipeline_detail;

void set_batched_compute_sync_compile_for_test(bool enable) noexcept {
    g_batched_cs_sync_compile_for_test.store(enable, std::memory_order_release);
}

void wait_batched_compute_pipelines_for_test(void* com_device) {
    auto* dev = static_cast<XsDevice*>(com_device);
    if (!dev || !dev->gpl_cache)
        return;
    dev->gpl_cache->scheduler.wait_kinds({PipelineJobKind::BatchedCompute});
}

bool batched_compute_pipeline_skip_scan(const void* com_pso) noexcept {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    if (!p || !p->entry || !p->entry->compute)
        return true;
    const PipelineEntry& e = *p->entry;
    if (e.batched_cs_resolved.load(std::memory_order_acquire))
        return e.batched_cs_pipeline.load(std::memory_order_acquire) == VK_NULL_HANDLE;
    return e.batched_cs_queued.load(std::memory_order_acquire);
}

VkPipeline ensure_batched_compute_pipeline(const void* com_pso) {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    if (!p || !p->entry || !p->entry->compute || !p->dev || !p->dev->ctx ||
        !p->dev->ctx->instance_compute_runs_enabled())
        return VK_NULL_HANDLE;
    PipelineEntry& e = *p->entry;
    // Lock-free fast path once resolved (ready pipeline or ineligible/failed).
    if (__builtin_expect(e.batched_cs_resolved.load(std::memory_order_acquire), 1))
        return e.batched_cs_pipeline.load(std::memory_order_acquire);
    ensure_compute_pipeline(com_pso);
    const DiagConfig& diag = p->dev->ctx->config().diag;
    if (!e.pipeline || e.launch != LaunchLayout::RootRegisters || e.reads_thread_counts ||
        (diag.shader_is_overridden(e.program_hash) && !diag.shader_has_batched_override(e.program_hash))) {
        e.batched_cs_resolved.store(true, std::memory_order_release);
        return VK_NULL_HANDLE;
    }
    XsDevice* dev = p->dev;
    if (const VkPipeline shared = try_lookup_family_batched_pipeline(dev, e.batched_family_id)) {
        e.batched_cs_family_owned.store(true, std::memory_order_release);
        e.batched_cs_pipeline.store(shared, std::memory_order_release);
        e.batched_cs_resolved.store(true, std::memory_order_release);
        std::call_once(e.batched_cs_once, [&] { e.batched_cs_bytes.reset(); });
        return shared;
    }
    if (g_batched_cs_sync_compile_for_test.load(std::memory_order_acquire)) {
        build_batched_compute_pipeline_for_entry(dev, e);
        return e.batched_cs_pipeline.load(std::memory_order_acquire);
    }
    // Claim startup-prewarmed pipeline first (zero disk I/O / zero driver restore on Close), else restore-only
    // synchronously if warm in PipelineBinaryStore (<1 ms, never translates or cold-compiles on Close); otherwise
    // compile asynchronously on pso62-prep workers so Close never stalls and falls back cleanly until ready.
    // Note: uses immutable `e.cs_size` (never touches `e.batched_cs_bytes` outside `batched_cs_once`).
    PipelineBinaryStore* store = dev->ctx->binary_store();
    if (store && !is_program_passed_over(e.program_hash)) {
        const StoreKey cs_skey = store_key_compute_batched(e.program_hash, e.cs_size);
        const auto cs_keys = compute_aliases(cs_skey, e.program_hash, /*batched=*/true);
        std::call_once(e.batched_cs_restore_once, [&] {
            if (e.batched_cs_resolved.load(std::memory_order_acquire))
                return;
            if (const VkPipeline prewarmed = try_claim_prewarmed_batched_compute(dev, e, cs_skey)) {
                publish_batched_compute_pipeline(dev, e, prewarmed);
                dev->ctx->record_compute_instancing_variant();
                record_compute_manifest(dev, cs_skey);
                e.batched_cs_resolved.store(true, std::memory_order_release);
                std::call_once(e.batched_cs_once, [&] { e.batched_cs_bytes.reset(); });
                return;
            }
            if (const VkPipeline restored = try_restore_batched_compute_from_alias(dev, e, store, cs_keys)) {
                publish_batched_compute_pipeline(dev, e, restored);
                dev->ctx->record_compute_instancing_variant();
                if (dev->gpl_cache)
                    ++dev->gpl_cache->binary_hits;
                record_compute_manifest(dev, cs_skey);
                e.batched_cs_resolved.store(true, std::memory_order_release);
                std::call_once(e.batched_cs_once, [&] { e.batched_cs_bytes.reset(); });
            }
        });
        if (e.batched_cs_resolved.load(std::memory_order_acquire))
            return e.batched_cs_pipeline.load(std::memory_order_acquire);
    }
    if (!e.batched_cs_queued.exchange(true, std::memory_order_acq_rel))
        enqueue_batched_compute_prepare(dev, p->entry);
    return e.batched_cs_pipeline.load(std::memory_order_acquire);
}

void set_batched_mesh_sync_compile_for_test(bool enable) noexcept {
    g_batched_ms_sync_compile_for_test.store(enable, std::memory_order_release);
}

void wait_batched_mesh_pipelines_for_test(void* com_device) {
    auto* dev = static_cast<XsDevice*>(com_device);
    if (!dev || !dev->gpl_cache)
        return;
    dev->gpl_cache->scheduler.wait_kinds({PipelineJobKind::BatchedMesh});
}

VkPipeline ensure_batched_mesh_pipeline(const void* com_pso) {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    if (!p || !p->entry || p->entry->compute || !p->entry->mesh || !p->dev || !p->dev->ctx)
        return VK_NULL_HANDLE;
    PipelineEntry& e = *p->entry;
    if (__builtin_expect(e.batched_ms_resolved.load(std::memory_order_acquire), 1))
        return e.batched_ms_pipeline.load(std::memory_order_acquire);
    if (__builtin_expect(e.gfx_deferred && (!e.ready.load(std::memory_order_acquire) || !e.pipeline), 0))
        ensure_graphics_pipeline(com_pso);
    const DiagConfig& diag = p->dev->ctx->config().diag;
    const uint64_t ms_hash = e.stage_hash[0];
    const uint64_t ps_hash = e.has_ps ? e.stage_hash[1] : 0u;
    if (!e.pipeline || !e.quad_mask_info || !batched_mesh_overrides_eligible(diag, e.has_ps, ms_hash, ps_hash)) {
        e.batched_ms_resolved.store(true, std::memory_order_release);
        return VK_NULL_HANDLE;
    }
    XsDevice* dev = p->dev;
    if (g_batched_ms_sync_compile_for_test.load(std::memory_order_acquire) || !dev->gpl_cache) {
        build_batched_mesh_pipeline_for_entry(dev, e);
        return e.batched_ms_pipeline.load(std::memory_order_acquire);
    }
    // Restore-only fast path if warm in PipelineBinaryStore (or already in gpl.pr / gpl.fs); else async background
    // build on Upgrade workers so Close never stalls.
    const auto info = e.quad_mask_info;
    PipelineBinaryStore* store = dev->ctx->binary_store();
    if (info->is_gpl && info->fs_slot && info->fo_lib && !is_program_passed_over(ms_hash) &&
        (!e.has_ps || !is_program_passed_over(ps_hash))) {
        GplCache::PrKey prk = info->base_prk;
        prk.batched = true;
        prk.prune_outputs = false;
        prk.live_outputs = {};
        prk.root_image_classes.clear();
        prk.root_buffer_meta.clear();
        prk.root_image_meta.clear();
        prk.user_data_consts.clear();
        auto existing_pr = dev->gpl_cache->pr.find(prk);
        const bool pr_ready = existing_pr && existing_pr->lib_ready.load(std::memory_order_acquire) && existing_pr->lib;
        const auto pr_keys = pr_aliases(prk, dev->ctx->vrs());
        const bool pr_warm = !pr_ready && store &&
                             (store->contains_alias(pr_keys.active) ||
                              (pr_keys.active != pr_keys.reusable && store->contains_alias(pr_keys.reusable)));
        bool fs_ok = true;
        if (e.has_ps) {
            GplCache::FsKey fsk = info->base_fsk;
            fsk.batched = true;
            fsk.quad_sample_mask = false;
            fsk.root_image_classes.clear();
            fsk.root_buffer_meta.clear();
            fsk.root_image_meta.clear();
            fsk.user_data_consts.clear();
            auto existing_fs = dev->gpl_cache->fs.find(fsk);
            const bool fs_ready =
                existing_fs && existing_fs->lib_ready.load(std::memory_order_acquire) && existing_fs->lib;
            const auto fs_keys = fs_aliases(fsk, dev->ctx->vrs());
            const bool fs_warm = !fs_ready && store &&
                                 (store->contains_alias(fs_keys.active) ||
                                  (fs_keys.active != fs_keys.reusable && store->contains_alias(fs_keys.reusable)));
            fs_ok = fs_ready || fs_warm;
        }
        if ((pr_ready || pr_warm) && fs_ok) {
            std::call_once(e.batched_ms_restore_once, [&] {
                if (e.batched_ms_resolved.load(std::memory_order_acquire))
                    return;
                build_batched_mesh_pipeline_for_entry(dev, e);
            });
            if (e.batched_ms_resolved.load(std::memory_order_acquire))
                return e.batched_ms_pipeline.load(std::memory_order_acquire);
        }
    }
    if (!e.batched_ms_queued.exchange(true, std::memory_order_acq_rel))
        enqueue_batched_mesh_prepare(dev, p->entry);
    return e.batched_ms_pipeline.load(std::memory_order_acquire);
}

} // namespace host::gfx
