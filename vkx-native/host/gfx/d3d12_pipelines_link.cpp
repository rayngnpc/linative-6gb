// Dead-export pruning (unconditionally on unless shader overrides, DiagConfig::shader_override, are active): a
// pre-rasterisation library's vertex or mesh program writes only the user output words its pipeline's pixel program
// loads. A separately compiled GPL library cannot see its pixel stage, and the RTX 5080's compiler keeps every output
// even when it could (measured: identical registers and code with and without a reading pixel stage), so the work only
// dead outputs need stays otherwise.
//
// Soundness: the live set is the words the pipeline's base fragment library loads, as its translation states them. A
// fragment library restored from the store came from the same translator (aliases are scoped by translator_version,
// which folds in the translator sources' digest; content keys by SPIR-V), so it loads the same words, and its sidecar
// carries them (FsSidecar::input_words). Every other fragment library a pruned library links with (PGO-specialized,
// quad-sample-mask) is checked at link time (fragment_reads_within).
//
// Warm starts: the words come from the fragment library's slot or its stored sidecar, never from translating the pixel
// program; a sidecar written before they were stored is upgraded once by the translation that learns them.
#include "gfx/d3d12_pipelines_internal.h"

#include <atomic>
#include <cstdlib>
#include <string_view>

namespace host::gfx {

namespace pipeline_detail {

namespace {

std::atomic<int> g_prune_override{-1}; // -1 = default (on unless shader_override), 0 = off, 1 = on

} // namespace

bool prune_dead_exports_enabled() noexcept {
    const int ov = g_prune_override.load(std::memory_order_relaxed);
    if (ov >= 0)
        return ov != 0;
    // A wildcard shader override (unit tests setting diag.shader_override without a hash list) keeps every output;
    // a scoped GFX_SHADER_OVERRIDE_DIR only suppresses pruning on pipelines whose own stages are overridden.
    const DiagConfig& diag = runtime_config().vk.diag;
    return !(diag.shader_override && !diag.shader_override_scoped);
}

void set_prune_dead_exports_for_test(int state) noexcept {
    g_prune_override.store(state, std::memory_order_relaxed);
}

namespace {

// The words fragment library `fsk`'s stored sidecar states (false: no store, no alias, or a sidecar without them).
// Pixel shader input words are pure shader-interface metadata and never depend on VRS dynamic state, so under
// GFX_VRS=1 a missing VRS alias falls back to the mode-off sidecar (avoiding eager CPU translation of ~70k unused
// deferred boot PSOs whose VRS binaries have not been built).
bool stored_input_words(XsDevice* dev, const GplCache::FsKey& fsk, InterfaceWords& out, bool stock = false) {
    PipelineBinaryStore* store = dev->ctx ? dev->ctx->binary_store() : nullptr;
    if (!store)
        return false;
    auto read_mode = [&](bool vrs) -> bool {
        std::vector<uint8_t> sc_bytes;
        FsSidecar sc;
        const auto aliases = fs_aliases(fsk, vrs);
        const uint64_t base = runtime_config().base_translator_version;
        if (stock && base && store->lookup_alias_sidecar(library_alias_key(store_key_fs(fsk), base, vrs), sc_bytes) &&
            decode_fs_sidecar(sc_bytes, sc) && sc.has_input_words) {
            out = sc.stock_input_words.value_or(sc.input_words);
            return true;
        }
        if (!aliases.lookup_sidecar_readonly(*store, sc_bytes) || !decode_fs_sidecar(sc_bytes, sc) ||
            !sc.has_input_words || (stock && !sc.stock_input_words))
            return false;
        out = stock ? *sc.stock_input_words : sc.input_words;
        return true;
    };
    const bool vrs = dev->ctx->vrs();
    return read_mode(vrs) || (vrs && read_mode(false));
}

} // namespace

void upgrade_fs_sidecar_input_words(XsDevice* dev, const StoreKey& ckey, FsSidecar& sc, const ProgramTranslation& t) {
    // Input words and the original interface may be absent from older sidecars.
    PipelineBinaryStore* store = dev->ctx ? dev->ctx->binary_store() : nullptr;
    const bool replaced = t.has_stock_input_words && t.stock_input_words != t.input_words;
    if (!store || (sc.has_input_words && sc.input_words == t.input_words &&
                   (!replaced || sc.stock_input_words == t.stock_input_words)))
        return;
    sc.has_input_words = true;
    sc.input_words = t.input_words;
    if (replaced)
        sc.stock_input_words = t.stock_input_words;
    SidecarWriter w;
    encode_fs_sidecar(sc, w);
    if (store->rewrite_sidecar(ckey, w.data(), w.size()) && dev->gpl_cache)
        dev->gpl_cache->input_word_upgrades.fetch_add(1, std::memory_order_relaxed);
}

void upgrade_fs_sidecar_input_words(XsDevice* dev, const StoreKey& ckey, const ProgramTranslation& t) {
    PipelineBinaryStore* store = dev->ctx ? dev->ctx->binary_store() : nullptr;
    std::vector<uint8_t> sc_bytes;
    std::vector<PipelineBinaryBlob> blobs;
    FsSidecar sc;
    if (store && store->lookup(ckey, sc_bytes, blobs) && decode_fs_sidecar(sc_bytes, sc))
        upgrade_fs_sidecar_input_words(dev, ckey, sc, t);
}

bool stage_is_overridden(const GraphicsPipelineDesc& desc) noexcept {
    const DiagConfig& diag = runtime_config().vk.diag;
    if (!diag.shader_override)
        return false;
    return (desc.ps.present() && diag.shader_is_overridden(desc.ps.hash_fnv1a)) ||
           (desc.vs.present() && diag.shader_is_overridden(desc.vs.hash_fnv1a)) ||
           (desc.ms.present() && diag.shader_is_overridden(desc.ms.hash_fnv1a)) ||
           (desc.hs.present() && diag.shader_is_overridden(desc.hs.hash_fnv1a)) ||
           (desc.ds.present() && diag.shader_is_overridden(desc.ds.hash_fnv1a)) ||
           (desc.gs.present() && diag.shader_is_overridden(desc.gs.hash_fnv1a));
}

bool uses_monolithic_override(const GraphicsPipelineDesc& desc) noexcept {
    return desc.ms.present() && stage_is_overridden(desc);
}

namespace {

bool translate_pixel_slot(XsDevice* dev, const GplCache::FsKey& fsk, const ShaderProgramRef& ps, ProgramTranslation& t,
                          std::vector<RecordedLiteralSampler>& recorded_samplers) {
    PipelineBinaryStore* store = dev->ctx ? dev->ctx->binary_store() : nullptr;
    TranslationContext tc = make_translation_context(dev, store ? &recorded_samplers : nullptr);
    tc.stage = ProgramStage::Pixel;
    tc.dual_src_blend = fsk.dual_src_blend;
    tc.full_precision_rt_mask = fsk.full_precision_rt_mask;
    tc.quad_sample_mask = fsk.quad_sample_mask;
    tc.root_image_classes = fsk.root_image_classes;
    tc.root_buffer_meta = fsk.root_buffer_meta;
    tc.root_image_meta = fsk.root_image_meta;
    if (!find_translation(ps.hash_fnv1a, ps.guest_ptr, ps.size_bytes, tc, t) || t.stage != ProgramStage::Pixel)
        return false;
    if (dev->gpl_cache) {
        dev->gpl_cache->input_word_translations.fetch_add(1, std::memory_order_relaxed);
        dev->gpl_cache->fs.get_or_add(fsk)->publish_from_translation(ps.hash_fnv1a, t);
    }
    // A library stored before its sidecar carried the words: store them, so the next start reads them.
    StoreKey ckey;
    if (store && store->alias_target(fs_aliases(fsk, dev->ctx->vrs()).active, ckey) &&
        ckey == content_key_fs(fsk, t, recorded_samplers, dev->ctx->vrs()))
        upgrade_fs_sidecar_input_words(dev, ckey, t);
    return true;
}

bool stock_pixel_input_words(XsDevice* dev, const GplCache::FsKey& fsk, const ShaderProgramRef& ps, InterfaceWords& out,
                             bool allow_translate) {
    out = {};
    if (!fsk.has_ps)
        return true;
    const DiagConfig& diag = runtime_config().vk.diag;
    if (!diag.shader_is_overridden(ps.hash_fnv1a))
        return pixel_input_words(dev, fsk, ps, out, allow_translate);
    if (dev->gpl_cache)
        if (const auto slot = dev->gpl_cache->fs.find(fsk);
            slot && slot->stock_input_words_known.load(std::memory_order_acquire)) {
            out = slot->stock_input_words;
            return true;
        }
    if (stored_input_words(dev, fsk, out, /*stock=*/true)) {
        if (dev->gpl_cache)
            dev->gpl_cache->fs.get_or_add(fsk)->publish_stock_input_words(out);
        return true;
    }
    if (!allow_translate || !ps.present())
        return false;
    TranslationContext tc = make_translation_context(dev, nullptr);
    tc.stage = ProgramStage::Pixel;
    tc.dual_src_blend = fsk.dual_src_blend;
    tc.full_precision_rt_mask = fsk.full_precision_rt_mask;
    tc.quad_sample_mask = fsk.quad_sample_mask;
    tc.root_image_classes = fsk.root_image_classes;
    tc.root_buffer_meta = fsk.root_buffer_meta;
    tc.root_image_meta = fsk.root_image_meta;
    tc.ignore_overrides = true;
    ProgramTranslation t;
    if (!find_translation(ps.hash_fnv1a, ps.guest_ptr, ps.size_bytes, tc, t) || t.stage != ProgramStage::Pixel ||
        !t.has_stock_input_words)
        return false;
    out = t.stock_input_words;
    if (dev->gpl_cache) {
        dev->gpl_cache->input_word_translations.fetch_add(1, std::memory_order_relaxed);
        dev->gpl_cache->fs.get_or_add(fsk)->publish_stock_input_words(out);
    }
    return true;
}

} // namespace

bool stored_pixel_input_words_readonly(XsDevice* dev, const GplCache::FsKey& fsk, InterfaceWords& out, bool stock) {
    out = {};
    if (!fsk.has_ps)
        return true;
    if (dev->gpl_cache) {
        if (const auto slot = dev->gpl_cache->fs.find(fsk)) {
            if (!stock && slot->input_words_known.load(std::memory_order_acquire)) {
                out = slot->input_words;
                return true;
            }
            if (stock && slot->stock_input_words_known.load(std::memory_order_acquire)) {
                out = slot->stock_input_words;
                return true;
            }
        }
    }
    return stored_input_words(dev, fsk, out, stock);
}

bool resolve_pixel_input_words_pair(XsDevice* dev, const GplCache::FsKey& fsk, const ShaderProgramRef& ps,
                                    bool allow_translate, InterfaceWords& out_live, InterfaceWords& out_stock) {
    out_live = {};
    out_stock = {};
    if (!fsk.has_ps)
        return true;
    const DiagConfig& diag = runtime_config().vk.diag;
    const bool ps_overridden = diag.shader_is_overridden(ps.hash_fnv1a);
    if (!ps_overridden) {
        if (!pixel_input_words(dev, fsk, ps, out_live, allow_translate))
            return false;
        out_stock = out_live;
        return true;
    }
    const bool got_stock = stock_pixel_input_words(dev, fsk, ps, out_stock, allow_translate);
    out_live = {{~0ull, ~0ull}};
    return got_stock;
}

bool pixel_input_words(XsDevice* dev, const GplCache::FsKey& fsk, const ShaderProgramRef& ps, InterfaceWords& out,
                       bool allow_translate) {
    out = {};
    if (!fsk.has_ps)
        return true; // no pixel program: no user input is loaded
    if (dev->gpl_cache)
        if (const auto slot = dev->gpl_cache->fs.find(fsk);
            slot && slot->input_words_known.load(std::memory_order_acquire)) {
            out = slot->input_words;
            return true;
        }
    if (stored_input_words(dev, fsk, out)) {
        if (dev->gpl_cache)
            dev->gpl_cache->fs.get_or_add(fsk)->publish_input_words(out);
        return true;
    }
    if (!allow_translate || !ps.present())
        return false;
    // The fragment library's translation context, field for field as its FsKey gives it (ensure_fs_lib,
    // pgo_build_fragment_library, the quad-sample-mask variant).
    std::vector<RecordedLiteralSampler> recorded_samplers;
    ProgramTranslation t;
    if (!translate_pixel_slot(dev, fsk, ps, t, recorded_samplers))
        return false;
    out = t.input_words;
    return true;
}

bool has_stored_fs_alias(XsDevice* dev, const GraphicsPipelineDesc& desc) {
    if (!desc.ps.present() || !dev || !dev->ctx)
        return false;
    PipelineBinaryStore* store = dev->ctx->binary_store();
    if (!store)
        return false;
    const GplCache::FsKey fsk = make_fs_key(desc);
    StoreKey ckey{};
    const bool vrs = dev->ctx->vrs();
    return store->alias_target(fs_aliases(fsk, vrs).active, ckey) ||
           (vrs && store->alias_target(fs_aliases(fsk, false).active, ckey));
}

void link_live_outputs(XsDevice* dev, const GraphicsPipelineDesc& desc, GplCache::PrKey& prk, bool allow_translate) {
    prk.prune_outputs = false;
    prk.live_outputs = {};
    // A tessellation or geometry stage consumes the vertex program's outputs itself.
    if (!prune_dead_exports_enabled() || stage_is_overridden(desc) || desc.hs.present() || desc.ds.present() ||
        desc.gs.present())
        return;
    InterfaceWords live;
    if (!pixel_input_words(dev, make_fs_key(desc), desc.ps, live, allow_translate))
        return; // the fragment library refuses loudly by itself; keep the generic library
    prk.prune_outputs = true;
    prk.live_outputs = live;
}

bool stock_pruned_pr_key(XsDevice* dev, const GraphicsPipelineDesc& desc, bool allow_translate, StoreKey& out) {
    out = {};
    if (!dev || !prune_dead_exports_enabled() || !stage_is_overridden(desc) || desc.hs.present() || desc.ds.present() ||
        desc.gs.present())
        return false;
    InterfaceWords live;
    if (!stock_pixel_input_words(dev, make_fs_key(desc), desc.ps, live, allow_translate))
        return false;
    GplCache::PrKey prk = make_pr_key(desc);
    prk.prune_outputs = true;
    prk.live_outputs = live;
    out = store_key_pr(prk);
    return true;
}

bool fragment_reads_within(XsDevice* dev, const GplCache::PrKey& prk, const GplCache::FsKey& fsk,
                           const ShaderProgramRef& ps) {
    if (!prk.prune_outputs)
        return true;
    InterfaceWords words;
    return pixel_input_words(dev, fsk, ps, words) && prk.live_outputs.contains(words);
}

} // namespace pipeline_detail

} // namespace host::gfx
