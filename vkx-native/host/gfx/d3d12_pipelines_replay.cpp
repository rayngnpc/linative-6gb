#include "gfx/d3d12_pipelines_internal.h"
#include "gfx/pipeline_capture.h"

namespace host::gfx {

using namespace pipeline_detail;

AliasRebindResult rebind_graphics_pipeline_aliases(void* com_device, const GraphicsPipelineDesc& desc,
                                                   bool allow_prune) {
    AliasRebindResult out{};
    auto* dev = static_cast<XsDevice*>(com_device);
    ensure_store_active_epoch(dev);
    if (!dev || !dev->ctx)
        return out;
    PipelineBinaryStore* store = dev->ctx->binary_store();
    if (!store)
        return out;
    const bool mesh = desc.ms.present();
    const bool rect = desc.d3d_topology_type == kConsoleRectListType;
    const bool prune = allow_prune && prune_dead_exports_enabled();

    // 1. Fragment shader library alias, first: with dead-export pruning its sidecar states the input words the
    //    pre-rasterisation key is pruned against (a sidecar stored before it carried them is upgraded here).
    if (!desc.ps.present()) {
        out.fs_done = true;
    } else {
        const GplCache::FsKey fsk = make_fs_key(desc);
        const StoreKey fs_skey = store_key_fs(fsk);
        const auto fs_keys = fs_aliases(fsk, dev->ctx->vrs());
        out.has_fs = true;
        out.fs_lo = fs_skey.lo;
        out.fs_hi = fs_skey.hi;
        bool fs_promoted = false;
        if (fs_keys.warm(*store, nullptr, &fs_promoted)) {
            out.fs_rebound = fs_promoted;
            InterfaceWords words;
            if (prune)
                (void)pixel_input_words(dev, fsk, desc.ps, words);
            out.fs_done = true;
        } else {
            std::vector<RecordedLiteralSampler> recorded_samplers;
            TranslationContext tc = make_translation_context(dev, &recorded_samplers);
            tc.stage = ProgramStage::Pixel;
            tc.dual_src_blend = fsk.dual_src_blend;
            tc.full_precision_rt_mask = fsk.full_precision_rt_mask;
            ProgramTranslation tps;
            if (find_translation(desc.ps.hash_fnv1a, desc.ps.guest_ptr, desc.ps.size_bytes, tc, tps) &&
                tps.stage == ProgramStage::Pixel &&
                (!tps.needs_uniform_control_flow || dev->ctx->supports_uniform_control_flow()) &&
                (!tps.needs_image_int64_atomics || dev->ctx->supports_image_int64_atomics()) &&
                tps.launch == LaunchLayout::RootRegisters) {
                if (dev->gpl_cache) {
                    const auto slot = dev->gpl_cache->fs.get_or_add(fsk);
                    slot->publish_from_translation(desc.ps.hash_fnv1a, tps);
                }
                const StoreKey fs_ckey = content_key_fs(fsk, tps, recorded_samplers, dev->ctx->vrs());
                if (store->contains(fs_ckey)) {
                    if (prune_dead_exports_enabled())
                        upgrade_fs_sidecar_input_words(dev, fs_ckey, tps);
                    if (fs_keys.put(*store, fs_ckey)) {
                        out.fs_done = true;
                        out.fs_rebound = true;
                    }
                } else {
                    out.fs_done = true;
                    out.fs_changed = true;
                }
            }
        }
    }
    // 2. Pre-rasterisation library alias (pruned against the words the fragment library's sidecar now states, unless
    //    the caller certifies generic keys: a replay of a legacy gpl_used.bin)
    {
        GplCache::PrKey prk = make_pr_key(desc);
        if (prune)
            link_live_outputs(dev, desc, prk, /*allow_translate=*/true);
        const StoreKey pr_skey = store_key_pr(prk);
        out.has_pr = true;
        out.pr_lo = pr_skey.lo;
        out.pr_hi = pr_skey.hi;
        const auto pr_keys = pr_aliases(prk, dev->ctx->vrs());
        bool pr_promoted = false;
        if (pr_keys.warm(*store, nullptr, &pr_promoted)) {
            out.pr_rebound = pr_promoted;
            out.pr_done = true;
        } else {
            std::vector<RecordedLiteralSampler> recorded_samplers;
            TranslationContext tc = make_translation_context(dev, &recorded_samplers);
            struct Named {
                const ShaderProgramRef* ref;
                ProgramStage stage;
                VkShaderStageFlagBits vk;
            };
            const Named pre_order[4] = {mesh ? Named{&desc.ms, ProgramStage::Mesh, VK_SHADER_STAGE_MESH_BIT_EXT}
                                             : Named{&desc.vs, ProgramStage::Vertex, VK_SHADER_STAGE_VERTEX_BIT},
                                        {&desc.hs, ProgramStage::Hull, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT},
                                        {&desc.ds, ProgramStage::Domain, VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT},
                                        {&desc.gs, ProgramStage::Geometry, VK_SHADER_STAGE_GEOMETRY_BIT}};
            ProgramTranslation t[4];
            GplPreRasterDesc prd{};
            prd.polygon_mode = prk.polygon_mode;
            prd.depth_clamp_enable = prk.depth_clamp;
            prd.conservative_raster = prk.conservative_raster;
            prd.patch_control_points = prk.patch_control_points;
            bool ok = true;
            for (int i = 0; i < 4; ++i) {
                const Named& n = pre_order[i];
                if (!n.ref->present())
                    continue;
                configure_stage_translation(tc, n.stage, prk.vertex_payload, rect,
                                            prk.prune_outputs ? &prk.live_outputs : nullptr);
                if (!find_translation(n.ref->hash_fnv1a, n.ref->guest_ptr, n.ref->size_bytes, tc, t[i]) ||
                    t[i].stage != n.stage ||
                    (t[i].needs_uniform_control_flow && !dev->ctx->supports_uniform_control_flow()) ||
                    (t[i].needs_image_int64_atomics && !dev->ctx->supports_image_int64_atomics()) ||
                    t[i].launch != LaunchLayout::RootRegisters ||
                    (n.stage == ProgramStage::Mesh && !mesh_limits_refusal(t[i], dev->ctx->mesh_limits()).empty())) {
                    ok = false;
                    break;
                }
                const bool full_sg = n.stage == ProgramStage::Mesh && t[i].full_subgroups;
                const uint32_t req_sg = graphics_required_subgroup(n.stage, t[i]);
                prd.stages[prd.stage_count++] = {n.vk,    &t[i].spirv, &t[i].specialisation,
                                                 full_sg, req_sg,      t[i].native_abi};
                if (tc.rect_list_stage) {
                    if (desc.gs.present() || desc.hs.present() || t[i].rect_stage.empty()) {
                        ok = false;
                        break;
                    }
                    prd.stages[prd.stage_count++] = {
                        VK_SHADER_STAGE_GEOMETRY_BIT, &t[i].rect_stage, nullptr, false, 0, t[i].native_abi};
                }
            }
            if (ok) {
                const StoreKey pr_ckey =
                    content_key_pr(prk, prd, t[0].root_key, t[0].inputs, recorded_samplers, dev->ctx->vrs());
                if (store->contains(pr_ckey)) {
                    if (pr_keys.put(*store, pr_ckey)) {
                        out.pr_done = true;
                        out.pr_rebound = true;
                    }
                } else {
                    out.pr_done = true;
                    out.pr_changed = true;
                }
            }
        }
    }

    return out;
}
GraphicsPipelineStoreKeys graphics_pipeline_store_keys(const GraphicsPipelineDesc& desc, void* com_device,
                                                       bool allow_translate) noexcept {
    GraphicsPipelineStoreKeys out{};
    GplCache::PrKey prk = make_pr_key(desc);
    const StoreKey generic_pr = store_key_pr(prk);
    if (com_device && prune_dead_exports_enabled()) {
        auto* dev = static_cast<XsDevice*>(com_device);
        if (allow_translate)
            (void)ensure_gpl_cache(dev); // the words a translation learns are kept on the fragment slot, once
        link_live_outputs(dev, desc, prk, allow_translate);
        StoreKey stock_pruned{};
        if (stock_pruned_pr_key(dev, desc, allow_translate, stock_pruned)) {
            out.stock_pruned_pr_lo = stock_pruned.lo;
            out.stock_pruned_pr_hi = stock_pruned.hi;
        }
    }
    const StoreKey pr = prk.prune_outputs ? store_key_pr(prk) : generic_pr;
    out.pr_lo = pr.lo;
    out.pr_hi = pr.hi;
    out.generic_pr_lo = generic_pr.lo;
    out.generic_pr_hi = generic_pr.hi;
    const GplCache::FsKey fsk = make_fs_key(desc);
    GplCache::FsKey qfsk = fsk;
    qfsk.quad_sample_mask = true;
    const StoreKey fs_qsm = store_key_fs(qfsk);
    out.fs_qsm_lo = fs_qsm.lo;
    out.fs_qsm_hi = fs_qsm.hi;
    if (desc.ps.present()) {
        const StoreKey fs = store_key_fs(fsk);
        out.has_fs = true;
        out.fs_lo = fs.lo;
        out.fs_hi = fs.hi;
    }
    out.mono_direct_override = uses_monolithic_override(desc);
    return out;
}
namespace {

VkSampleCountFlagBits sample_count_from_d3d(uint32_t cnt) noexcept {
    switch (cnt) {
    case 2:
        return VK_SAMPLE_COUNT_2_BIT;
    case 4:
        return VK_SAMPLE_COUNT_4_BIT;
    case 8:
        return VK_SAMPLE_COUNT_8_BIT;
    case 16:
        return VK_SAMPLE_COUNT_16_BIT;
    default:
        return VK_SAMPLE_COUNT_1_BIT;
    }
}

bool blend_rt0_dual_source(const D3D12RenderTargetBlendDesc& rt0) noexcept {
    if (rt0.blend_enable == 0)
        return false;
    const auto is_src1 = [](uint32_t f) noexcept { return f >= 16u && f <= 19u; };
    return is_src1(rt0.src_blend) || is_src1(rt0.dest_blend) || is_src1(rt0.src_blend_alpha) ||
           is_src1(rt0.dest_blend_alpha);
}

uint8_t full_precision_rt_mask_from_d3d(const D3D12RtFormatArray& rtf) noexcept {
    uint8_t mask = 0;
    const uint32_t n = rtf.num_render_targets < 8u ? rtf.num_render_targets : 8u;
    for (uint32_t i = 0; i < n; ++i)
        if (is_full_precision_vk_format(map_dxgi_format_strict(rtf.rt_formats[i])))
            mask |= uint8_t(1u << i);
    return mask;
}

GplCache::PrKey make_pr_key_from_header(const CapturedPipelineHeader& h) noexcept {
    const bool mesh = h.program_size[6] != 0;
    GplCache::PrKey prk{};
    prk.mesh = mesh;
    prk.rect_list = h.topology_type == kConsoleRectListType;
    prk.vertex_payload = vertex_translation_payload(mesh, h.program_size[4] != 0);
    const int main_idx = mesh ? 6 : 0;
    if (h.program_size[main_idx] != 0) {
        prk.main_hash = h.program_hash[main_idx];
        prk.main_size = h.program_size[main_idx];
    }
    if (h.program_size[3] != 0) {
        prk.hs_hash = h.program_hash[3];
        prk.hs_size = h.program_size[3];
    }
    if (h.program_size[2] != 0) {
        prk.ds_hash = h.program_hash[2];
        prk.ds_size = h.program_size[2];
    }
    if (h.program_size[4] != 0) {
        prk.gs_hash = h.program_hash[4];
        prk.gs_size = h.program_size[4];
    }
    prk.polygon_mode = h.rasterizer.fill_mode == 2u ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL;
    prk.depth_clamp = h.rasterizer.depth_clip_enable == 0;
    prk.conservative_raster = h.rasterizer.conservative_raster;
    return prk;
}

GplCache::FsKey make_fs_key_from_header(const CapturedPipelineHeader& h) noexcept {
    GplCache::FsKey fsk{};
    fsk.has_ps = h.program_size[1] != 0;
    if (fsk.has_ps) {
        fsk.ps_hash = h.program_hash[1];
        fsk.ps_size = h.program_size[1];
    }
    fsk.samples = sample_count_from_d3d(h.sample_desc.count);
    fsk.dual_src_blend = fsk.has_ps && blend_rt0_dual_source(h.rt0_blend);
    fsk.full_precision_rt_mask = fsk.has_ps ? full_precision_rt_mask_from_d3d(h.rt_formats) : uint8_t(0);
    return fsk;
}

template <typename Fn> void parallel_for_range(size_t count, unsigned threads, Fn&& fn) {
    if (count == 0)
        return;
    const unsigned n = std::max(1u, std::min<unsigned>(threads, unsigned(count)));
    if (n == 1) {
        fn(size_t{0}, count);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(n - 1);
    const size_t chunk = (count + n - 1) / n;
    for (unsigned t = 1; t < n; ++t) {
        const size_t begin = size_t(t) * chunk;
        const size_t end = std::min(count, begin + chunk);
        if (begin < end)
            pool.emplace_back([&, begin, end] { fn(begin, end); });
    }
    fn(size_t{0}, std::min(count, chunk));
    for (auto& t : pool)
        t.join();
}

} // namespace

void classify_captured_pipelines(void* com_device, const PipelineCaptureIndex& cap, const ReplayClassifyOptions& opts,
                                 std::vector<GraphicsPipelineStoreKeys>& out_keys) {
    const size_t n = cap.pipelines.size();
    out_keys.assign(n, {});
    if (n == 0)
        return;
    const bool prune_active = opts.allow_prune && com_device != nullptr && prune_dead_exports_enabled();
    const unsigned threads = std::max(1u, opts.threads);
    const DiagConfig& diag = runtime_config().vk.diag;
    auto header_stage_overridden = [&](const CapturedPipelineHeader& h) noexcept {
        if (!diag.shader_override)
            return false;
        for (int s : {0, 1, 2, 3, 4, 6})
            if (h.program_size[s] != 0 && diag.shader_is_overridden(h.program_hash[s]))
                return true;
        return false;
    };
    if (!prune_active) {
        parallel_for_range(n, threads, [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i) {
                CapturedPipelineHeader h{};
                if (!peek_captured_pipeline_header(cap, i, h))
                    continue;
                const StoreKey gen_pr = store_key_pr(make_pr_key_from_header(h));
                GraphicsPipelineStoreKeys& sk = out_keys[i];
                sk.pr_lo = sk.generic_pr_lo = gen_pr.lo;
                sk.pr_hi = sk.generic_pr_hi = gen_pr.hi;
                const GplCache::FsKey fsk = make_fs_key_from_header(h);
                GplCache::FsKey qfsk = fsk;
                qfsk.quad_sample_mask = true;
                const StoreKey qsm = store_key_fs(qfsk);
                sk.fs_qsm_lo = qsm.lo;
                sk.fs_qsm_hi = qsm.hi;
                if (h.program_size[1] != 0) {
                    const StoreKey fs = store_key_fs(fsk);
                    sk.has_fs = true;
                    sk.fs_lo = fs.lo;
                    sk.fs_hi = fs.hi;
                }
                sk.mono_direct_override = h.program_size[6] != 0 && header_stage_overridden(h);
                sk.desc_hash = h.desc_hash;
                sk.root_hash = h.root_hash;
            }
        });
        return;
    }

    auto* dev = static_cast<XsDevice*>(com_device);
    struct Parsed {
        GplCache::PrKey prk{};
        GplCache::FsKey fsk{};
        StoreKey generic_pr{};
        StoreKey fs{};
        StoreKey fs_qsm{};
        uint64_t desc_hash = 0;
        uint64_t root_hash = 0;
        uint32_t fs_idx = UINT32_MAX;
        bool has_ps = false;
        bool has_ms = false;
        bool has_hs_ds_gs = false;
        bool stage_overridden = false;
    };
    std::vector<Parsed> parsed(n);
    parallel_for_range(n, threads, [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) {
            CapturedPipelineHeader h{};
            if (!peek_captured_pipeline_header(cap, i, h))
                continue;
            Parsed& p = parsed[i];
            p.prk = make_pr_key_from_header(h);
            p.generic_pr = store_key_pr(p.prk);
            p.desc_hash = h.desc_hash;
            p.root_hash = h.root_hash;
            p.has_ps = h.program_size[1] != 0;
            p.has_ms = h.program_size[6] != 0;
            p.has_hs_ds_gs = h.program_size[3] != 0 || h.program_size[2] != 0 || h.program_size[4] != 0;
            p.stage_overridden = header_stage_overridden(h);
            p.fsk = make_fs_key_from_header(h);
            {
                GplCache::FsKey qfsk = p.fsk;
                qfsk.quad_sample_mask = true;
                p.fs_qsm = store_key_fs(qfsk);
            }
            if (p.has_ps)
                p.fs = store_key_fs(p.fsk);
        }
    });

    struct UniqueFs {
        GplCache::FsKey fsk{};
        bool need_live = false;
        bool need_stock = false;
        bool allow_translate = false;
        bool has_live = false;
        bool has_stock = false;
        InterfaceWords live_words{};
        InterfaceWords stock_words{};
    };
    std::vector<UniqueFs> unique_fs;
    std::unordered_map<GplCache::FsKey, uint32_t, GplCache::FsHash> fs_map;
    fs_map.reserve(std::min<size_t>(n, 16384));
    bool any_translate = false;
    for (size_t i = 0; i < n; ++i) {
        Parsed& p = parsed[i];
        if (!p.has_ps || p.has_hs_ds_gs)
            continue;
        auto [it, fresh] = fs_map.emplace(p.fsk, uint32_t(unique_fs.size()));
        if (fresh) {
            const bool want =
                opts.translate_all_pruned ||
                (opts.want_translate_fs && opts.want_translate_fs(p.fs.lo, p.fs.hi, p.fs_qsm.lo, p.fs_qsm.hi));
            unique_fs.push_back({p.fsk, false, false, want});
            any_translate |= want;
        }
        p.fs_idx = it->second;
        UniqueFs& u = unique_fs[p.fs_idx];
        u.need_live |= !p.stage_overridden;
        u.need_stock |= p.stage_overridden;
    }
    if (any_translate)
        (void)ensure_gpl_cache(dev);

    // Resolve unique FsKeys in parallel: read-only sidecar lookup first (no disk alias writes for unused shaders),
    // translating each missing used pixel shader at most once.
    {
        std::atomic<size_t> next{0};
        auto resolve_worker = [&] {
            for (size_t idx; (idx = next.fetch_add(1, std::memory_order_relaxed)) < unique_fs.size();) {
                UniqueFs& u = unique_fs[idx];
                const bool ps_overridden = diag.shader_is_overridden(u.fsk.ps_hash);
                if (!ps_overridden) {
                    if (stored_pixel_input_words_readonly(dev, u.fsk, u.live_words, /*stock=*/false)) {
                        u.has_live = true;
                        u.has_stock = true;
                        u.stock_words = u.live_words;
                        continue;
                    }
                } else {
                    if (stored_pixel_input_words_readonly(dev, u.fsk, u.stock_words, /*stock=*/true)) {
                        u.has_stock = true;
                        continue;
                    }
                }
                const bool missing = (u.need_live && !u.has_live) || (u.need_stock && !u.has_stock);
                if (!missing || !u.allow_translate)
                    continue;
                const auto pit = cap.programs.find(u.fsk.ps_hash);
                if (pit == cap.programs.end() || pit->second.size != u.fsk.ps_size)
                    continue;
                const ShaderProgramRef ps_ref{pit->second.data, u.fsk.ps_size, u.fsk.ps_hash};
                InterfaceWords live_w{}, stock_w{};
                if (resolve_pixel_input_words_pair(dev, u.fsk, ps_ref, /*allow_translate=*/true, live_w, stock_w)) {
                    if (!ps_overridden) {
                        u.has_live = true;
                        u.has_stock = true;
                        u.live_words = live_w;
                        u.stock_words = stock_w;
                    } else {
                        u.has_stock = true;
                        u.stock_words = stock_w;
                    }
                }
            }
        };
        const unsigned wn = std::max(1u, std::min<unsigned>(threads, unsigned(unique_fs.size())));
        std::vector<std::thread> pool;
        pool.reserve(wn > 0 ? wn - 1 : 0);
        for (unsigned t = 1; t < wn; ++t)
            pool.emplace_back(resolve_worker);
        resolve_worker();
        for (auto& t : pool)
            t.join();
    }

    // Lock-free final store-key assembly across all pipelines.
    parallel_for_range(n, threads, [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) {
            const Parsed& p = parsed[i];
            GraphicsPipelineStoreKeys& sk = out_keys[i];
            StoreKey pr = p.generic_pr;
            StoreKey stock_pruned{};
            if (!p.has_hs_ds_gs) {
                if (!p.stage_overridden) {
                    if (!p.has_ps || (p.fs_idx != UINT32_MAX && unique_fs[p.fs_idx].has_live)) {
                        GplCache::PrKey pruned = p.prk;
                        pruned.prune_outputs = true;
                        pruned.live_outputs = p.has_ps ? unique_fs[p.fs_idx].live_words : InterfaceWords{};
                        pr = store_key_pr(pruned);
                    }
                } else {
                    if (!p.has_ps || (p.fs_idx != UINT32_MAX && unique_fs[p.fs_idx].has_stock)) {
                        GplCache::PrKey pruned = p.prk;
                        pruned.prune_outputs = true;
                        pruned.live_outputs = p.has_ps ? unique_fs[p.fs_idx].stock_words : InterfaceWords{};
                        stock_pruned = store_key_pr(pruned);
                    }
                }
            }
            sk.pr_lo = pr.lo;
            sk.pr_hi = pr.hi;
            sk.generic_pr_lo = p.generic_pr.lo;
            sk.generic_pr_hi = p.generic_pr.hi;
            sk.stock_pruned_pr_lo = stock_pruned.lo;
            sk.stock_pruned_pr_hi = stock_pruned.hi;
            sk.fs_qsm_lo = p.fs_qsm.lo;
            sk.fs_qsm_hi = p.fs_qsm.hi;
            if (p.has_ps) {
                sk.has_fs = true;
                sk.fs_lo = p.fs.lo;
                sk.fs_hi = p.fs.hi;
            }
            sk.mono_direct_override = p.has_ms && p.stage_overridden;
            sk.desc_hash = p.desc_hash;
            sk.root_hash = p.root_hash;
        }
    });
}

} // namespace host::gfx
