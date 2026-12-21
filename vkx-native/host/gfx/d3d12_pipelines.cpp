#include "diag/diag.h"
#include "gfx/d3d12_pipelines_internal.h"
#include "gfx/dlss_rr_spatial_bypass.h"
#include "os/thread.h"

namespace host::gfx {

using namespace pipeline_detail;

const std::array<void*, 16>& pso_vtable() {
    static const auto vt = [] {
        auto t = make_unimplemented_vtable<kNamePso, 16>();
        t[1] = reinterpret_cast<void*>(&add_ref<XsPipelineState>);
        t[2] = reinterpret_cast<void*>(&pso_release);
        t[6] = reinterpret_cast<void*>(&set_name<XsPipelineState>); // XboxBvhBuilder.dll+0xc4f6
        return t;
    }();
    return vt;
}

namespace pipeline_detail {

void record_post_boot_graphics_pso_miss(XsDevice* dev, const PipelineEntry& entry, uint64_t desc_hash,
                                        uint32_t root_key, bool captured, bool scheduled, uint64_t rip,
                                        const GraphicsBuildMissInfo& miss) {
    if (!dev || !dev->gpl_cache || !miss.newly_built)
        return;
    const bool is_compile_miss = miss.pr_cold_compile || miss.fs_cold_compile || miss.non_gpl_compile;
    const bool is_restore_miss = !is_compile_miss && (miss.pr_lazy_restore || miss.fs_lazy_restore);
    const bool is_link_miss = !is_compile_miss && !is_restore_miss && miss.sync_link;
    if (!is_compile_miss && !is_restore_miss && !is_link_miss)
        return;
    const char* kind = "link";
    if (is_compile_miss) {
        kind = "compile";
        dev->gpl_cache->graphics_post_boot_slot86_compile_misses.fetch_add(1, std::memory_order_relaxed);
    } else if (is_restore_miss) {
        kind = "restore";
        dev->gpl_cache->graphics_post_boot_slot86_restore_misses.fetch_add(1, std::memory_order_relaxed);
    } else {
        dev->gpl_cache->graphics_post_boot_slot86_link_misses.fetch_add(1, std::memory_order_relaxed);
    }
    if (captured)
        record_gpl_post_boot_pso(dev, desc_hash, root_key);
    char qid[256];
    DIAG(gfx_graphics_pso_miss,
         "slot=86 kind=%s state_key=0x%016llx vs=0x%016llx ps=0x%016llx gs=0x%016llx patches=0 pr_miss=%d "
         "fs_miss=%d captured=%d scheduled=%d id=%s caller=0x%llx",
         kind, static_cast<unsigned long long>(entry.hash), static_cast<unsigned long long>(entry.stage_hash[0]),
         static_cast<unsigned long long>(entry.stage_hash[1]), static_cast<unsigned long long>(entry.stage_hash[2]),
         int(miss.pr_cold_compile || miss.pr_lazy_restore), int(miss.fs_cold_compile || miss.fs_lazy_restore),
         int(captured), int(scheduled), diag::quote(qid, sizeof qid, entry.identity.c_str()),
         static_cast<unsigned long long>(rip));
}

} // namespace pipeline_detail

GFX_MS_ABI int32_t device_create_pipeline_state(XsDevice* self, const D3D12PipelineStateStreamDesc* sd, const Guid*,
                                                void** out) {
    const GuestThread::CallScope in_call("Device#86 CreatePipelineState");
    const uint64_t rip = CALLER;
    if (!sd || !sd->stream || !out)
        return kE_INVALIDARG;
    GraphicsPipelineDesc desc;
    decode_graphics_pipeline_stream(*sd, desc, rip); // stops loudly on anything it cannot read
    uint64_t desc_hash = 0;
    GraphicsBuildMissInfo miss{};
    auto entry = build_graphics(self, desc, rip, false, {}, &desc_hash, true, &miss);
    bool captured = false;
    if ((entry->gfx_deferred || entry->pipeline) &&
        desc.raw_root_signature) { // kept for the prebuild's replay (pipeline_capture.h)
        const auto* rs = static_cast<XsRootSignature*>(desc.raw_root_signature);
        capture_graphics_pipeline(desc, rs->blob, desc_hash, rs->blob_hash);
        captured = !runtime_config().pipeline_capture_path.empty();
    }
    const uint32_t root_key = root_key_of(desc.raw_root_signature);
    if (self && self->gpl_cache && self->gpl_cache->boot_drain_done.load(std::memory_order_acquire) &&
        miss.newly_built) {
        if (entry->gfx_deferred && entry->deferred_gfx) {
            // Stay lazy until first draw: record miss & capture into gpl_used/gpl_post_boot_psos only if drawn.
            auto& dlink = *entry->deferred_gfx;
            dlink.post_boot_miss_pending = true;
            dlink.post_boot_captured = captured;
            dlink.post_boot_desc_hash = desc_hash;
            dlink.post_boot_root_key = root_key;
            dlink.post_boot_pr_cold = miss.pr_cold_compile;
            dlink.post_boot_fs_cold = miss.fs_cold_compile;
            dlink.post_boot_pr_lazy = miss.pr_lazy_restore;
            dlink.post_boot_fs_lazy = miss.fs_lazy_restore;
            dlink.post_boot_sync_link = miss.sync_link;
        } else {
            record_post_boot_graphics_pso_miss(self, *entry, desc_hash, root_key, captured, entry->compile_at_create,
                                               rip, miss);
        }
    }
    auto* pso = new_pso(self, std::move(entry), desc.raw_root_signature);
    if (pso->entry->compile_at_create)
        start_graphics_pipeline(pso, /*high_priority=*/false);
    *out = pso;
    return kS_OK;
}

// Slot 62 (0x14247fe66; XboxBvhBuilder.dll+0xc4e1): (desc, 0, 0, riid on the stack, out on the stack)
GFX_MS_ABI int32_t device_create_compute_pipeline(XsDevice* self, const D3D12ComputePipelineStateDesc* d, void*, void*,
                                                  const Guid*, void** out) {
    const uint64_t rip = CALLER;
    if (!d || !out)
        return kE_INVALIDARG;
    ComputePipelineDesc desc;
    decode_compute_pipeline_desc(*d, desc, rip);
    auto entry = create_lazy_compute(self, desc, rip);
    *out = new_pso(self, std::move(entry), desc.raw_root_signature);
    return kS_OK;
}

// Slot 55 (0x14247a5c2): derive a cached variant. Refused: the game then calls slot 86 (q42 2.3).
GFX_MS_ABI int32_t device_derive_pso_55(XsDevice* self, void* cached, uint32_t patches, const void*, const Guid*,
                                        void** out) {
    const uint64_t rip = CALLER;
    if (out)
        *out = nullptr;
    const uint64_t n = ++self->slot55_calls;
    logf("[gfx] device slot 55 (derive cached pipeline) #%llu: cached %p, %u patches: refused (E_NOTIMPL)\n",
         static_cast<unsigned long long>(n), cached, patches);
    if (self && self->gpl_cache && self->gpl_cache->boot_drain_done.load(std::memory_order_acquire)) {
        self->gpl_cache->graphics_post_boot_slot55_misses.fetch_add(1, std::memory_order_relaxed);
        DIAG(gfx_graphics_pso_miss,
             "slot=55 kind=derive_refused state_key=0x%016llx vs=0x0 ps=0x0 gs=0x0 patches=%u pr_miss=0 fs_miss=0 "
             "captured=0 scheduled=0 id=\"\" caller=0x%llx",
             static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(cached)), patches,
             static_cast<unsigned long long>(rip));
    }
    return kE_NOTIMPL;
}

GraphicsPsoMissStats device_graphics_pso_misses(void* com_device) noexcept {
    GraphicsPsoMissStats out{};
    const auto* dev = com_device ? static_cast<const XsDevice*>(com_device) : active_com_device();
    if (!dev || !dev->gpl_cache)
        return out;
    out.slot55_misses = dev->gpl_cache->graphics_post_boot_slot55_misses.load(std::memory_order_relaxed);
    out.slot86_compile_misses =
        dev->gpl_cache->graphics_post_boot_slot86_compile_misses.load(std::memory_order_relaxed);
    out.slot86_restore_misses =
        dev->gpl_cache->graphics_post_boot_slot86_restore_misses.load(std::memory_order_relaxed);
    out.slot86_link_misses = dev->gpl_cache->graphics_post_boot_slot86_link_misses.load(std::memory_order_relaxed);
    return out;
}

// Slot 57 (0x142477578): rehydrate a precached graphics PSO from its 0x108-byte node description (q42 1). Refused
// with E_NOTIMPL, a code the game's check (0x144e9b660) does not treat as device loss: the entry is skipped and the
// pipeline is created through slot 86 at first use. Each call is logged with its key (a hash of the description).
GFX_MS_ABI int32_t device_rehydrate_pso_57(XsDevice* self, const void* node_desc, const Guid*, void** out) {
    if (out)
        *out = nullptr;
    const uint64_t n = ++self->slot57_calls;
    const uint64_t key = node_desc ? fnv1a(node_desc, 0x108) : 0;
    logf("[gfx] device slot 57 (cached pipeline) #%llu: key 0x%016llx: refused (E_NOTIMPL)\n",
         static_cast<unsigned long long>(n), static_cast<unsigned long long>(key));
    return kE_NOTIMPL;
}

// Slot 67 (0x1424800d5): (desc, riid, out). Refused: a failed slot 67 returns null and the game calls slot 62.
GFX_MS_ABI int32_t device_deserialize_compute_67(XsDevice* self, const void* desc, const Guid*, void** out) {
    if (out)
        *out = nullptr;
    const uint64_t n = ++self->slot67_calls;
    logf("[gfx] device slot 67 (cached compute pipeline) #%llu: desc %p: refused (E_NOTIMPL)\n",
         static_cast<unsigned long long>(n), desc);
    return kE_NOTIMPL;
}

// Slot 101 stays a loud stop (q60): the shipped shader databases never select the ray-tracing state-object branch;
// all 64 ray-intersection programs are ordinary compute programs over the builder's structure.
GFX_MS_ABI int32_t device_create_state_object_101() {
    stopf(CALLER, "device slot 101 CreateStateObject (ray-tracing pipelines) is not implemented");
}

void ensure_compute_pipeline(const void* com_pso) {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    if (!p || !p->entry || !p->entry->compute)
        return;
    if (!p->entry->ready.load(std::memory_order_acquire) || !p->entry->pipeline)
        materialize_compute(p->dev, p->entry);
    if (p->entry->pipeline && !p->entry->compute_bound_flag.load(std::memory_order_relaxed) &&
        !p->entry->compute_bound_flag.exchange(true, std::memory_order_relaxed)) {
        if (p->dev && p->dev->gpl_cache) {
            p->dev->gpl_cache->compute_bound.fetch_add(1, std::memory_order_relaxed);
            record_compute_manifest(p->dev, p->entry->cs_store_key);
        }
    }
}

namespace {

VkPipeline ensure_quad_sample_mask_entry(XsDevice* dev, PipelineEntry& e);

void start_quad_sample_mask_pipeline(XsDevice* dev, std::shared_ptr<PipelineEntry> entry) {
    if (!dev || !entry || entry->compute ||
        entry->quad_sample_mask_pipeline.load(std::memory_order_acquire) != VK_NULL_HANDLE ||
        entry->quad_sample_mask_done.load(std::memory_order_acquire))
        return;
    if (entry->quad_sample_mask_queued.exchange(true, std::memory_order_acq_rel))
        return;
    GplCache& gpl = ensure_gpl_cache(dev);
    const PipelineJobKey key{entry->hash, 0, PipelineJobKind::QuadSampleMask};
    const uint64_t tag = entry->stage_hash[1] ? entry->stage_hash[1] : entry->hash;
    std::string label = entry->identity;
    gpl.scheduler.submit(
        key, PipelineJobPriority::Critical,
        [dev, entry = std::move(entry)]() -> PipelineJobOutcome {
            (void)ensure_quad_sample_mask_entry(dev, *entry);
            return PipelineJobOutcome::Completed;
        },
        tag, std::move(label));
}

} // namespace

namespace pipeline_detail {

void report_pipeline_worker_exception(const char* worker, const std::string& identity, const char* why) noexcept {
    char qid[256];
    char qwhy[256];
    DIAG(gfx_pipeline_worker_exception, "worker=%s id=%s why=%s", worker ? worker : "unknown",
         diag::quote(qid, sizeof qid, identity.c_str()),
         diag::quote(qwhy, sizeof qwhy, why ? why : "unknown exception"));
}

} // namespace pipeline_detail

void start_quad_sample_mask_pipeline(const void* com_pso) {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    if (!p || !p->entry || p->entry->compute || !p->dev)
        return;
    start_quad_sample_mask_pipeline(p->dev, p->entry);
}

void start_graphics_pipeline(const void* com_pso, bool high_priority) {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    if (!p || !p->entry || !p->entry->gfx_deferred || p->entry->ready.load(std::memory_order_acquire) || !p->dev ||
        !p->dev->gpl_cache)
        return;
    if (high_priority) {
        if (p->entry->link_promoted.exchange(true, std::memory_order_acq_rel))
            return;
        p->entry->link_queued.store(true, std::memory_order_release);
    } else {
        if (p->entry->link_queued.exchange(true, std::memory_order_acq_rel))
            return;
    }
    XsDevice* dev = p->dev;
    GplCache& gpl = *dev->gpl_cache;
    const PipelineJobPriority prio = high_priority ? PipelineJobPriority::Critical : PipelineJobPriority::Session;
    // Schedule library-granular FS and PR jobs deduplicated by store key ahead of the fast-link job so multiple PSOs
    // sharing a stage coalesce onto one build and PR/FS compile in parallel before fast-linking.
    if (auto fs_slot = std::static_pointer_cast<GplCache::FsSlot>(p->entry->sched_fs_slot);
        fs_slot && fs_slot->deferred && !fs_slot->lib_ready.load(std::memory_order_acquire)) {
        const PipelineJobKey fs_key{fs_slot->store_key.lo, fs_slot->store_key.hi, PipelineJobKind::GfxFsLib};
        gpl.scheduler.submit(
            fs_key, prio,
            [dev, &gpl, fs_slot]() -> PipelineJobOutcome {
                ensure_fs_lib(dev, *fs_slot);
                if (!fs_slot->lib && !fs_slot->refusal.empty())
                    gpl.scheduler.record_failure(PipelineJobKind::GfxFsLib, fs_slot->fsk.ps_hash, fs_slot->identity,
                                                 fs_slot->refusal);
                return PipelineJobOutcome::Done;
            },
            fs_slot->fsk.ps_hash, fs_slot->identity);
    }
    if (auto pr_slot = std::static_pointer_cast<GplCache::PrSlot>(p->entry->sched_pr_slot);
        pr_slot && pr_slot->deferred && !pr_slot->lib_ready.load(std::memory_order_acquire)) {
        const PipelineJobKey pr_key{pr_slot->store_key.lo, pr_slot->store_key.hi, PipelineJobKind::GfxPrLib};
        gpl.scheduler.submit(
            pr_key, prio,
            [dev, &gpl, pr_slot]() -> PipelineJobOutcome {
                ensure_pr_lib(dev, *pr_slot);
                if (!pr_slot->lib && !pr_slot->refusal.empty())
                    gpl.scheduler.record_failure(PipelineJobKind::GfxPrLib, pr_slot->prk.main_hash, pr_slot->identity,
                                                 pr_slot->refusal);
                return PipelineJobOutcome::Done;
            },
            pr_slot->prk.main_hash, pr_slot->identity);
    }
    auto entry = p->entry;
    const PipelineJobKey link_key{entry->hash, 0, PipelineJobKind::GfxLink};
    const uint64_t tag = entry->hash;
    std::string label = entry->identity;
    gpl.scheduler.submit(
        link_key, prio,
        [dev, &gpl, entry = std::move(entry)]() -> PipelineJobOutcome {
            if (!entry->ready.load(std::memory_order_acquire))
                materialize_graphics(dev, *entry);
            if (!entry->pipeline && !entry->refusal.empty())
                gpl.scheduler.record_failure(PipelineJobKind::GfxLink, entry->hash, entry->identity, entry->refusal);
            return PipelineJobOutcome::Completed;
        },
        tag, std::move(label));
}

void ensure_graphics_pipeline(const void* com_pso) {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    if (!p || !p->entry || p->entry->compute || !p->entry->gfx_deferred)
        return;
    if (!p->entry->ready.load(std::memory_order_acquire))
        materialize_graphics(p->dev, *p->entry);
    if (!p->entry->pipeline)
        refused_at_creation(*p->entry, p->entry->create_rip);
}

bool pipeline_graphics_sample_mask(const void* com_pso, uint32_t& out_mask) noexcept {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    if (!p || !p->entry || p->entry->compute)
        return false;
    out_mask = p->entry->static_sample_mask;
    return true;
}

namespace {

VkPipeline ensure_quad_sample_mask_entry(XsDevice* dev, PipelineEntry& e) {
    if (!dev || !dev->ctx || e.compute)
        return VK_NULL_HANDLE;
    auto& target = e.quad_sample_mask_pipeline;
    auto& once = e.quad_sample_mask_once;
    if (VkPipeline q = target.load(std::memory_order_acquire))
        return q;
    std::call_once(once, [&] {
        struct MarkDone {
            std::atomic<bool>& flag;
            ~MarkDone() { flag.store(true, std::memory_order_release); }
        } mark_done{e.quad_sample_mask_done};
        if (e.gfx_deferred && !e.ready.load(std::memory_order_acquire))
            materialize_graphics(dev, e);
        if (!e.pipeline)
            return;
        const auto info = e.quad_mask_info;
        if (!info)
            return;
        GuestThread::WaitScope wait("gfx_quad_sample_mask_compile", 0, diag::tl::Bucket::compile);
        const std::string qsm_id = e.identity + " [quad-sample-mask]";
        // Generic QSM fallback uses the same cached GPL PR+FS+FO path as `e.pipeline` even when the direct-buffer
        // variant (`mono_direct_override`) compiles monolithically; otherwise overridden mesh QSM draws bypass
        // PipelineBinaryStore and compile synchronously from scratch on every launch.
        if (info->is_gpl && dev->ctx->supports_gpl() && dev->gpl_cache) {
            GplCache& gpl = *dev->gpl_cache;
            std::shared_ptr<GplCache::PrSlot> pr_slot = info->pr_slot;
            if (!pr_slot || !pr_slot->lib)
                return;

            GplCache::FsKey fsk = info->base_fsk;
            fsk.quad_sample_mask = true;
            auto fs_slot = gpl.fs.get_or_add(fsk);
            std::call_once(fs_slot->built, [&] {
                const StoreKey fs_skey = store_key_fs(fsk);
                const StoreKey fs_akey = fs_aliases(fsk, dev->ctx->vrs()).active;
                fs_slot->store_key = fs_skey;
                fs_slot->alias_key = fs_akey;
                fs_slot->fsk = fsk;
                fs_slot->min_sample_shading = info->min_sample_shading;
                fs_slot->identity = qsm_id;
                const void* ps_ptr = fsk.has_ps && info->ps_bytes ? info->ps_bytes->data() : nullptr;
                const uint64_t ps_sz = fsk.has_ps ? (info->ps_bytes ? info->ps_bytes->size() : fsk.ps_size) : 0u;
                QsmFsBuildOutcome out =
                    build_or_restore_qsm_fs(dev, fsk, ps_ptr, ps_sz, info->min_sample_shading, qsm_id,
                                            /*try_prewarm=*/true, /*keep_lib=*/true);
                if (!out.ok || !out.lib) {
                    fs_slot->refusal = std::move(out.refusal);
                    return;
                }
                fs_slot->declared_buffer_slots = std::move(out.declared_buffer_slots);
                if (out.has_input_words)
                    fs_slot->publish_input_words(out.input_words);
                fs_slot->rt_use.store(out.rt_use, std::memory_order_release);
                fs_slot->all_addresses_from_descriptors.store(out.all_addresses_from_descriptors,
                                                              std::memory_order_release);
                fs_slot->in_cache.store(out.in_cache, std::memory_order_release);
                fs_slot->persisted = out.persisted;
                fs_slot->lib = out.lib;
                fs_slot->lib_ready.store(true, std::memory_order_release);
            });
            if (!fs_slot->lib)
                return;
            // Record used QSM fragment libraries (including the depth-only helper FS) in gpl_used*.bin so startup
            // prewarm and --prebuild cover them.
            if (!fs_slot->bound.exchange(true, std::memory_order_relaxed)) {
                gpl.fs_bound.fetch_add(1, std::memory_order_relaxed);
                record_gpl_manifest_fs(dev, *fs_slot);
            }
            // link_live_outputs read the base fragment library's words; the translator states the quad-sample-mask
            // variant's are the same (its prologue loads only built-ins), and a pruned library links with no variant
            // loading a word it does not write.
            {
                const ShaderProgramRef ps{info->ps_bytes ? info->ps_bytes->data() : nullptr,
                                          info->ps_bytes ? info->ps_bytes->size() : fsk.ps_size, fsk.ps_hash};
                if (!fragment_reads_within(dev, info->base_prk, fsk, ps))
                    return;
            }

            // Static pSampleMask MUST be 0xFFFFFFFF on quad_sample_mask variants so OMSetSampleMaskX can enable
            // samples even if the PSO's static sample_mask cleared bits.
            GplCache::FoKey fok = info->base_fok;
            fok.sample_mask = 0xFFFFFFFFu;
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
                fod.sample_mask = 0xFFFFFFFFu;
                fod.logic_op_enable = fok.logic_op_enable;
                fod.logic_op = fok.logic_op;
                std::string fwhy;
                fo_slot->lib = dev->ctx->create_gpl_fragment_output(fod, fwhy);
                if (fo_slot->lib)
                    ++gpl.fo_built;
            });
            if (!fo_slot->lib)
                return;

            VkPipeline libs[4];
            uint32_t lib_count = 0;
            if (!info->mesh) {
                VkPipeline vi_lib = info->vi_lib;
                if (!vi_lib) {
                    uint32_t vb = 0;
                    std::string vi_why;
                    vi_lib = build_or_get_vi_lib(dev, info->vi_topology, info->input_elements, pr_slot->vs_inputs, vb,
                                                 vi_why);
                }
                if (!vi_lib)
                    return;
                libs[lib_count++] = vi_lib;
            }
            libs[lib_count++] = pr_slot->lib;
            libs[lib_count++] = fs_slot->lib;
            libs[lib_count++] = fo_slot->lib;
            std::string lwhy;
            if (const VkPipeline pipe = dev->ctx->link_gpl_pipeline(libs, lib_count, lwhy))
                target.store(pipe, std::memory_order_release);
            return;
        }
        // Non-GPL fallback (e.g. llvmpipe): compile full monolithic graphics pipeline with quad_sample_mask = true.
        if (!info->non_gpl_desc)
            return;
        const GraphicsPipelineDesc& desc = info->non_gpl_desc->desc;
        const bool mesh = desc.ms.present();
        const bool rect = desc.d3d_topology_type == kConsoleRectListType;
        TranslationContext tc = make_translation_context(dev);
        HeapGraphicsPipeline gp{};
        gp.mesh = mesh;
        gp.desc = &desc;
        gp.topology = info->non_gpl_desc->vi_topology;
        gp.patch_control_points = desc.d3d_topology_type == 4 ? 1u : 0u;
        gp.quad_sample_mask = true;
        struct Named {
            const char* name;
            const ShaderProgramRef* ref;
            ProgramStage stage;
            VkShaderStageFlagBits vk;
        };
        const Named order[5] = {mesh ? Named{"MS", &desc.ms, ProgramStage::Mesh, VK_SHADER_STAGE_MESH_BIT_EXT}
                                     : Named{"VS", &desc.vs, ProgramStage::Vertex, VK_SHADER_STAGE_VERTEX_BIT},
                                {"HS", &desc.hs, ProgramStage::Hull, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT},
                                {"DS", &desc.ds, ProgramStage::Domain, VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT},
                                {"GS", &desc.gs, ProgramStage::Geometry, VK_SHADER_STAGE_GEOMETRY_BIT},
                                {"PS", &desc.ps, ProgramStage::Pixel, VK_SHADER_STAGE_FRAGMENT_BIT}};
        ProgramTranslation t[5];
        for (int i = 0; i < 5; ++i) {
            const Named& n = order[i];
            if (!n.ref->present())
                continue;
            configure_stage_translation(tc, n.stage, vertex_translation_payload(mesh, desc.gs.present()), rect);
            tc.dual_src_blend = n.stage == ProgramStage::Pixel && blends_dual_source(desc);
            tc.full_precision_rt_mask = n.stage == ProgramStage::Pixel ? full_precision_rt_mask(desc) : uint8_t(0);
            tc.quad_sample_mask = n.stage == ProgramStage::Pixel;
            if (!find_translation(n.ref->hash_fnv1a, n.ref->guest_ptr, n.ref->size_bytes, tc, t[i]) ||
                t[i].stage != n.stage)
                return;
            gp.stages[gp.stage_count++] = {n.vk,
                                           &t[i].spirv,
                                           &t[i].specialisation,
                                           n.stage == ProgramStage::Mesh && t[i].full_subgroups,
                                           graphics_required_subgroup(n.stage, t[i]),
                                           t[i].native_abi};
            if (tc.rect_list_stage && !t[i].rect_stage.empty())
                gp.stages[gp.stage_count++] = {
                    VK_SHADER_STAGE_GEOMETRY_BIT, &t[i].rect_stage, nullptr, false, 0, t[i].native_abi};
        }
        if (!desc.ps.present())
            gp.stages[gp.stage_count++] = {VK_SHADER_STAGE_FRAGMENT_BIT,
                                           &dev->ctx->quad_sample_mask_helper_spirv(),
                                           nullptr,
                                           false,
                                           0,
                                           gp.stage_count > 0 && gp.stages[0].native_v1};
        std::string why;
        if (!mesh) {
            uint32_t vb = 0;
            vertex_input_for(desc.input_elements, t[0].inputs, gp.bindings, gp.attributes, vb, why);
            if (!why.empty())
                return;
        }
        if (const VkPipeline pipe = dev->ctx->create_heap_graphics_pipeline(gp, why, dev->vk_cache, nullptr, qsm_id))
            target.store(pipe, std::memory_order_release);
    });
    return target.load(std::memory_order_acquire);
}

} // namespace

VkPipeline ensure_quad_sample_mask_graphics_pipeline(const void* com_pso) {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    if (!p || !p->entry || p->entry->compute || !p->dev || !p->dev->ctx)
        return VK_NULL_HANDLE;
    if (p->entry->gfx_deferred && !p->entry->ready.load(std::memory_order_acquire))
        ensure_graphics_pipeline(com_pso);
    return ensure_quad_sample_mask_entry(p->dev, *p->entry);
}

VkPipeline pipeline_vk(const void* com_pso) {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    if (!p || !p->entry || !p->entry->ready.load(std::memory_order_acquire))
        return VK_NULL_HANDLE;
    return p->entry->pipeline;
}
void pipeline_console_group(const void* com_pso, uint32_t out[3]) {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    for (int i = 0; i < 3; ++i)
        out[i] = p && p->entry ? p->entry->console_group[i] : 1;
}
LaunchLayout pipeline_launch(const void* com_pso) {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    return p && p->entry ? p->entry->launch : LaunchLayout::RootRegisters;
}
bool pipeline_reads_thread_counts(const void* com_pso) {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    return p && p->entry && p->entry->reads_thread_counts;
}
uint32_t pipeline_root_key(const void* com_pso) {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    return (p && p->entry && p->entry->ready.load(std::memory_order_acquire)) ? p->entry->root_key : 0;
}
const RootLayout* pipeline_root_layout(const void* com_pso, bool compute) {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    return p && p->root && p->entry && p->entry->compute == compute ? root_layout_of(p->root) : nullptr;
}
const RootLayout* pipeline_own_root_layout(const void* com_pso, bool compute) noexcept {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    return p && p->entry && p->entry->compute == compute ? p->entry->own_root_layout.get() : nullptr;
}
const ShaderUsedTableSlots* pipeline_used_table_slots(const void* com_pso) noexcept {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    return p && p->entry && p->entry->compute ? p->entry->used_table_slots.get() : nullptr;
}
const void* pipeline_checking_entry_key(const void* com_pso, bool compute, const char*& out_identity) noexcept {
    out_identity = "";
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    if (!p || !p->entry || p->entry->compute != compute)
        return nullptr;
    const PipelineEntry& e = *p->entry;
    out_identity = !e.identity.empty() ? e.identity.c_str() : e.canonical.c_str();
    return &e;
}
TableUavSlots pipeline_graphics_uav_slots(const void* com_pso, bool& out_unbounded, bool& out_directly_indexed,
                                          bool* out_direct_uav_image_possible) noexcept {
    out_unbounded = false;
    out_directly_indexed = false;
    if (out_direct_uav_image_possible)
        *out_direct_uav_image_possible = false;
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    if (!p || !p->entry || p->entry->compute)
        return {};
    out_unbounded = p->entry->uav_has_unbounded;
    out_directly_indexed = p->entry->own_directly_indexed;
    if (out_direct_uav_image_possible)
        *out_direct_uav_image_possible = p->entry->direct_uav_image_possible;
    return p->entry->uav_slots;
}
const void* pipeline_entry_of(const void* com_pso) {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    return p ? p->entry.get() : nullptr;
}
PipelineRtUse pipeline_rt_use(const void* com_pso) noexcept {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    return (p && p->entry) ? p->entry->rt_use.load(std::memory_order_acquire) : PipelineRtUse::Unknown;
}
PipelineImageUse pipeline_image_use(const void* com_pso) noexcept {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    return (p && p->entry) ? p->entry->image_use.load(std::memory_order_acquire) : PipelineImageUse::Unknown;
}
bool pipeline_all_addresses_from_descriptors(const void* com_pso) noexcept {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    if (!p || !p->entry || !p->dev)
        return false;
    PipelineEntry& e = *p->entry;
    if (e.compute) {
        if (__builtin_expect(!e.ready.load(std::memory_order_acquire) || !e.pipeline, 0))
            materialize_compute(p->dev, p->entry);
        return e.all_addrs_from_desc.load(std::memory_order_acquire);
    }
    if (__builtin_expect(e.gfx_deferred && (!e.ready.load(std::memory_order_acquire) || !e.pipeline), 0))
        ensure_graphics_pipeline(com_pso);
    const auto* pr = static_cast<const GplCache::PrSlot*>(e.pr_slot_ref);
    if (!pr || !pr->all_addresses_from_descriptors.load(std::memory_order_acquire))
        return false;
    if (e.has_ps) {
        const auto* fs = static_cast<const GplCache::FsSlot*>(e.fs_slot_ref);
        if (!fs || !fs->all_addresses_from_descriptors.load(std::memory_order_acquire))
            return false;
    }
    return true;
}
std::string describe_pipeline_entry(const void* entry) {
    const auto* e = static_cast<const PipelineEntry*>(entry);
    if (!e)
        return "none";
    char buf[32];
    std::snprintf(buf, sizeof buf, "0x%016llx", static_cast<unsigned long long>(e->hash));
    return e->identity.empty() ? std::string(buf) : std::string(buf) + " (" + e->identity + ")";
}
PipelineComputeInfo pipeline_compute_info(const void* com_pso) {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    if (!p || !p->entry || !p->entry->compute)
        return {};
    PipelineEntry& e = *p->entry;
    if (__builtin_expect(!e.ready.load(std::memory_order_acquire) || !e.pipeline, 0))
        materialize_compute(p->dev, p->entry);
    if (__builtin_expect(!e.compute_bound_flag.load(std::memory_order_relaxed), 0) && e.pipeline &&
        !e.compute_bound_flag.exchange(true, std::memory_order_relaxed)) {
        if (p->dev && p->dev->gpl_cache) {
            p->dev->gpl_cache->compute_bound.fetch_add(1, std::memory_order_relaxed);
            record_compute_manifest(p->dev, e.cs_store_key);
        }
    }
    const bool uses_rt = e.rt_use.load(std::memory_order_acquire) != PipelineRtUse::NoRt;
    const bool uses_images = e.image_use.load(std::memory_order_acquire) != PipelineImageUse::NoImages;
    note_translate_pipeline_use(true, uses_rt, uses_images);
    const bool all_addrs_from_desc = e.all_addrs_from_desc.load(std::memory_order_acquire);
    VkPipeline active_pipeline = e.pipeline;
    bool active_native_abi = e.native_abi;
    uint64_t active_batched_family = e.batched_family_id;
    bool dlss_rr_bypass = false;
    if (__builtin_expect(p->dev && p->dev->ctx && p->dev->ctx->dlss_rr_spatial_bypass_active() &&
                             active_pipeline != VK_NULL_HANDLE,
                         0)) {
        if (const DlssRrSpatialBypassEntry* bypass = find_dlss_rr_spatial_bypass(e.program_hash)) {
            std::call_once(e.dlss_rr_bypass_once, [&] {
                ProgramTranslation t;
                std::string why;
                const auto resolve_sampler = [&](const uint32_t words[4]) {
                    return literal_sampler_index(p->dev, words);
                };
                if (!build_dlss_rr_spatial_bypass_translation(*bypass, resolve_sampler, t, why)) {
                    char quoted[512];
                    DIAG(gpu_dlss_failed, "what=rr_spatial_bypass_desc hash=0x%016llx name=%s reason=%s",
                         static_cast<unsigned long long>(bypass->hash), std::string(bypass->name).c_str(),
                         diag::quote(quoted, sizeof quoted, why.c_str()));
                    return;
                }
                const std::string cname = std::string(bypass->name) + "#dlss_rr_bypass";
                const VkPipeline pipe = p->dev->ctx->create_heap_compute_pipeline(t, why, p->dev->vk_cache, cname);
                if (!pipe) {
                    char quoted[512];
                    DIAG(gpu_dlss_failed, "what=rr_spatial_bypass_compile hash=0x%016llx name=%s reason=%s",
                         static_cast<unsigned long long>(bypass->hash), std::string(bypass->name).c_str(),
                         diag::quote(quoted, sizeof quoted, why.c_str()));
                    return;
                }
                e.dlss_rr_bypass_pipeline.store(pipe, std::memory_order_release);
                DIAG(gpu_dlss_status, "what=rr_spatial_bypass_bound hash=0x%016llx name=%s",
                     static_cast<unsigned long long>(bypass->hash), std::string(bypass->name).c_str());
            });
            if (const VkPipeline rr_pipe = e.dlss_rr_bypass_pipeline.load(std::memory_order_acquire)) {
                active_pipeline = rr_pipe;
                active_native_abi = true;
                active_batched_family = 0;
                dlss_rr_bypass = true;
            }
        }
    }
    return {active_pipeline,
            e.root_key,
            {e.console_group[0], e.console_group[1], e.console_group[2]},
            e.launch,
            e.reads_thread_counts,
            e.uav_slots,
            e.uav_has_unbounded,
            e.table_uav_unbounded,
            e.wave_groups,
            e.has_global_store,
            all_addrs_from_desc,
            uses_rt,
            uses_images,
            e.direct_uav_image_possible,
            e.direct_heap_access,
            active_native_abi,
            active_batched_family,
            e.batched_variant_id,
            e.batched_flags,
            dlss_rr_bypass};
}
uint64_t pipeline_batched_family_id(const void* com_pso) noexcept {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    if (!p || !p->entry || !p->entry->compute)
        return 0;
    return p->entry->batched_family_id;
}
uint32_t device_pipelines_built(void* com_device) {
    return static_cast<XsDevice*>(com_device)->pipelines_built.load();
}

uint64_t pipeline_program_hash(const void* com_pso) {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    return p && p->entry ? p->entry->program_hash : 0;
}
uint64_t pipeline_ps_hash(const void* com_pso) {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    return (p && p->entry && !p->entry->compute && p->entry->has_ps) ? p->entry->stage_hash[1] : 0;
}
PipelineDrawInfo pipeline_draw_info(const void* com_pso) {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    if (!p || !p->entry)
        return {};
    PipelineEntry& e = *p->entry;
    if (__builtin_expect(e.gfx_deferred && (!e.ready.load(std::memory_order_acquire) || !e.pipeline), 0))
        ensure_graphics_pipeline(com_pso);
    if (__builtin_expect(!e.bound_recorded.load(std::memory_order_relaxed), 0)) {
        if (e.pr_bound_flag && !e.pr_bound_flag->load(std::memory_order_relaxed) &&
            !e.pr_bound_flag->exchange(true, std::memory_order_relaxed)) {
            if (p->dev && p->dev->gpl_cache) {
                p->dev->gpl_cache->pr_bound.fetch_add(1, std::memory_order_relaxed);
                if (e.pr_slot_ref)
                    record_gpl_manifest_pr(p->dev, *static_cast<const GplCache::PrSlot*>(e.pr_slot_ref));
            }
        }
        if (e.fs_bound_flag && !e.fs_bound_flag->load(std::memory_order_relaxed) &&
            !e.fs_bound_flag->exchange(true, std::memory_order_relaxed)) {
            if (p->dev && p->dev->gpl_cache) {
                p->dev->gpl_cache->fs_bound.fetch_add(1, std::memory_order_relaxed);
                if (e.fs_slot_ref)
                    record_gpl_manifest_fs(p->dev, *static_cast<const GplCache::FsSlot*>(e.fs_slot_ref));
            }
        }
        if (e.upgrade_pr_slot != nullptr && !e.upgrade_pr_queued.load(std::memory_order_relaxed) &&
            !e.upgrade_pr_queued.exchange(true, std::memory_order_acq_rel)) {
            enqueue_pruned_pr_upgrade(p->dev, std::static_pointer_cast<GplCache::PrSlot>(e.upgrade_pr_slot));
        }
        e.bound_recorded.store(true, std::memory_order_relaxed);
    }
    const bool uses_rt = e.rt_use.load(std::memory_order_acquire) != PipelineRtUse::NoRt;
    note_translate_pipeline_use(false, uses_rt);
    bool is_native = e.native_abi;
    if (!is_native) {
        if (const PipelineEntry::QuadMaskGfxInfo* qmi = e.quad_mask_info.get()) {
            uint8_t cached = qmi->native_abi_cached.load(std::memory_order_relaxed);
            if (__builtin_expect(cached == 0u, 0)) {
                const bool nat = p->dev && p->dev->ctx && p->dev->ctx->pipeline_is_native(e.pipeline);
                cached = nat ? 2u : 1u;
                if (e.pipeline != VK_NULL_HANDLE)
                    qmi->native_abi_cached.store(cached, std::memory_order_relaxed);
            }
            is_native = (cached == 2u);
        } else {
            is_native = p->dev && p->dev->ctx && p->dev->ctx->pipeline_is_native(e.pipeline);
        }
    }
    bool batched_ms_eligible = false;
    if (e.mesh && is_native && e.quad_mask_info != nullptr && p->dev && p->dev->ctx) {
        const DiagConfig& diag = p->dev->ctx->config().diag;
        const uint64_t ms_hash = e.stage_hash[0];
        const uint64_t ps_hash = e.has_ps ? e.stage_hash[1] : 0u;
        const bool ms_ok = !diag.shader_is_overridden(ms_hash) || diag.shader_has_batched_override(ms_hash);
        const bool ps_ok =
            !e.has_ps || !diag.shader_is_overridden(ps_hash) || diag.shader_has_batched_override(ps_hash);
        batched_ms_eligible = ms_ok && ps_ok;
    }
    PipelineDrawInfo info{e.pipeline,      e.topology_type, e.root_key,      e.vertex_bindings,
                          e.mesh,          e.blend_mask,    e.depth_reads,   e.depth_writes,
                          e.alias_rw_mask, e.static_sample_mask, &e.dyn_state, &e.fo_dyn_state,
                          uses_rt,         is_native,       e.has_ps,        batched_ms_eligible};
    if (__builtin_expect(e.split_ready.load(std::memory_order_acquire), 0))
        info.split = e.split_twin.get();
    return info;
}
uint32_t pipeline_vertex_bindings(const void* com_pso) {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    return (p && p->entry && p->entry->ready.load(std::memory_order_acquire)) ? p->entry->vertex_bindings : 0;
}
uint32_t pipeline_topology_type(const void* com_pso) {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    return p && p->entry ? p->entry->topology_type : 0;
}
PipelineProfileInfo pipeline_profile_info(const void* com_pso) {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    if (!p || !p->entry)
        return {};
    const PipelineEntry& e = *p->entry;
    return {e.hash,
            {e.stage_hash[0], e.stage_hash[1], e.stage_hash[2]},
            uint8_t(e.compute ? 1 : 0),
            uint8_t(e.mesh ? 1 : 0)};
}
std::string describe_pipeline(const void* com_pso) {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    char buf[64];
    std::snprintf(buf, sizeof buf, "0x%016llx", static_cast<unsigned long long>(p->entry ? p->entry->hash : 0));
    std::string s = buf;
    if (p->entry && !p->entry->identity.empty())
        s += " (" + p->entry->identity + ")";
    if (!p->name.empty())
        s += " \"" + narrow(p->name) + "\"";
    return s;
}

} // namespace host::gfx
