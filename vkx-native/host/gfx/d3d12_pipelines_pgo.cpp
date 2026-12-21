#include "diag/diag.h"
#include "gfx/d3d12_pipelines_pgo_internal.h"
#include "gfx/memory/memcpy_worker_pool.h"
#include "os/thread.h"

#include <thread>

namespace host::gfx {

static PipelineSchedulerConfig make_gpl_scheduler_config() {
    PipelineSchedulerConfig cfg{};
    cfg.on_exception = [](const std::string& label, const char* why) {
        pipeline_detail::report_pipeline_worker_exception("pipeline-sched", label, why);
    };
    return cfg;
}

GplCache::GplCache() : scheduler(make_gpl_scheduler_config()) {
    // Once per device; a few reads, nothing at frame time.
    const PipelineSchedulerStats s = scheduler.stats();
    const unsigned hw = std::thread::hardware_concurrency();
    host::os::CpuSet mask{};
    // the process mask now (capture_initial_process_affinity is never called in a run, so read it directly)
    const int affinity = os::get_process_affinity(mask) ? os::cpu_count(mask) : 0;
    int bg_cpus = 0;
    if (const BackgroundCcdAffinityFn fn = background_ccd_affinity_provider()) {
        host::os::CpuSet bg{};
        if (fn(bg))
            bg_cpus = os::cpu_count(bg);
    }
    DIAG_ALWAYS(cpu_workers,
                "hw=%u affinity=%d boot=%zu play=%zu critical=%zu memcpy=%zu bg_ccd_cpus=%d boot_auto=%d play_auto=%d",
                hw, affinity, s.boot_budget, s.play_budget, PipelineSchedulerConfig{}.critical_workers,
                memory::memcpy_workers_for(hw), bg_cpus, int(s.boot_auto), int(s.play_auto));
}
GplCache::~GplCache() = default;

namespace pipeline_detail {

std::atomic<int> g_pgo_override{-1}; // -1 = follow PgoConfig::specialize, 0 = off, 1 = on

bool canonicalize_image_class_facts(std::vector<ImageClassFact>& facts) noexcept {
    if (facts.empty())
        return true;
    if (facts.size() > 1u && !std::is_sorted(facts.begin(), facts.end()))
        std::sort(facts.begin(), facts.end());
    size_t write = 0;
    for (size_t i = 0; i < facts.size(); ++i) {
        const ImageClassFact f = facts[i];
        if (f.root_table >= 3u || (f.word1_byte_offset & 31u) != 4u)
            return false;
        const uint8_t mask = f.class_mask & kImageClassAll;
        if (mask == 0u)
            return false;
        ImageClassFact clean = f;
        clean.class_mask = mask;
        if (write > 0 && facts[write - 1].root_table == clean.root_table &&
            facts[write - 1].word1_byte_offset == clean.word1_byte_offset) {
            ImageClassFact& prev = facts[write - 1];
            if (prev.class_mask != clean.class_mask)
                return false;
            if (prev.root_dword == kImageClassAnyRootDword)
                prev.root_dword = clean.root_dword;
            else if (clean.root_dword != kImageClassAnyRootDword && prev.root_dword != clean.root_dword)
                return false;
            continue;
        }
        facts[write++] = clean;
    }
    facts.resize(write);
    return write != 0;
}

bool canonicalize_buffer_meta_facts(std::vector<BufferMetaFact>& facts) noexcept {
    if (facts.empty())
        return true;
    if (facts.size() > 1u && !std::is_sorted(facts.begin(), facts.end()))
        std::sort(facts.begin(), facts.end());
    size_t write = 0;
    for (size_t i = 0; i < facts.size(); ++i) {
        const BufferMetaFact f = facts[i];
        if (f.root_table >= 3u || (f.byte_offset & 3u) != 0u || uint32_t(f.byte_offset) + 16u > 0x10000u)
            return false;
        const uint8_t fm = uint8_t(f.field_mask & kBufMetaAll);
        if (!fm)
            return false;
        if ((fm & kBufMetaStride) && f.stride > 0x3fffu)
            return false;
        if ((fm & kBufMetaOobMode) && f.oob_mode > 3u)
            return false;
        if ((fm & kBufMetaFormat) && f.format > 127u)
            return false;
        if ((fm & kBufMetaBaseAlign) && !(f.base_align == 4u || f.base_align == 8u || f.base_align == 16u))
            return false;
        if ((fm & kBufMetaScalarExtent) &&
            (f.scalar_extent_min == 0ull || f.scalar_extent_min > kMaxBufferScalarExtent))
            return false;
        BufferMetaFact clean{};
        clean.root_table = f.root_table;
        clean.field_mask = fm;
        clean.byte_offset = f.byte_offset;
        clean.root_dword = f.root_dword;
        clean.stride = (fm & kBufMetaStride) ? f.stride : 0u;
        clean.oob_mode = (fm & kBufMetaOobMode) ? f.oob_mode : 0u;
        clean.format = (fm & kBufMetaFormat) ? f.format : 0u;
        clean.base_align = (fm & kBufMetaBaseAlign) ? f.base_align : 0u;
        clean.scalar_extent_min = (fm & kBufMetaScalarExtent) ? f.scalar_extent_min : 0ull;
        if (write > 0 && facts[write - 1].root_table == clean.root_table &&
            facts[write - 1].byte_offset == clean.byte_offset) {
            BufferMetaFact& prev = facts[write - 1];
            if (prev.root_dword == BufferMetaFact::kAnyRootDword)
                prev.root_dword = clean.root_dword;
            else if (clean.root_dword != BufferMetaFact::kAnyRootDword && prev.root_dword != clean.root_dword)
                return false;
            const uint8_t overlap = uint8_t(prev.field_mask & clean.field_mask);
            if ((overlap & kBufMetaStride) && prev.stride != clean.stride)
                return false;
            if ((overlap & kBufMetaOobMode) && prev.oob_mode != clean.oob_mode)
                return false;
            if ((overlap & kBufMetaFormat) && prev.format != clean.format)
                return false;
            if (clean.field_mask & kBufMetaStride)
                prev.stride = clean.stride;
            if (clean.field_mask & kBufMetaOobMode)
                prev.oob_mode = clean.oob_mode;
            if (clean.field_mask & kBufMetaFormat)
                prev.format = clean.format;
            if (clean.field_mask & kBufMetaBaseAlign)
                prev.base_align = (prev.field_mask & kBufMetaBaseAlign) ? std::min(prev.base_align, clean.base_align)
                                                                        : clean.base_align;
            if (clean.field_mask & kBufMetaScalarExtent)
                prev.scalar_extent_min = (prev.field_mask & kBufMetaScalarExtent)
                                             ? std::min(prev.scalar_extent_min, clean.scalar_extent_min)
                                             : clean.scalar_extent_min;
            prev.field_mask |= clean.field_mask;
            continue;
        }
        facts[write++] = clean;
    }
    facts.resize(write);
    return write != 0;
}

bool canonicalize_image_meta_facts(std::vector<ImageMetaFact>& facts) noexcept {
    if (facts.empty())
        return true;
    if (facts.size() > 1u && !std::is_sorted(facts.begin(), facts.end()))
        std::sort(facts.begin(), facts.end());
    size_t write = 0;
    for (size_t i = 0; i < facts.size(); ++i) {
        const ImageMetaFact f = facts[i];
        if (f.root_table >= 3u || (f.byte_offset & 3u) != 0u || uint32_t(f.byte_offset) + 32u > 0x10000u)
            return false;
        const uint8_t fm = uint8_t(f.field_mask & kImgMetaAll);
        if (!fm)
            return false;
        if ((fm & kImgMetaDescType) && f.desc_type >= 16u)
            return false;
        ImageMetaFact clean{};
        clean.root_table = f.root_table;
        clean.field_mask = fm;
        clean.byte_offset = f.byte_offset;
        clean.root_dword = f.root_dword;
        clean.is_cube_array = (fm & kImgMetaCubeArray) ? f.is_cube_array : false;
        clean.desc_type = (fm & kImgMetaDescType) ? f.desc_type : 0u;
        if (write > 0 && facts[write - 1].root_table == clean.root_table &&
            facts[write - 1].byte_offset == clean.byte_offset) {
            ImageMetaFact& prev = facts[write - 1];
            if (prev.root_dword == kImageClassAnyRootDword)
                prev.root_dword = clean.root_dword;
            else if (clean.root_dword != kImageClassAnyRootDword && prev.root_dword != clean.root_dword)
                return false;
            const uint8_t overlap = uint8_t(prev.field_mask & clean.field_mask);
            if ((overlap & kImgMetaCubeArray) && prev.is_cube_array != clean.is_cube_array)
                return false;
            if ((overlap & kImgMetaDescType) && prev.desc_type != clean.desc_type)
                return false;
            if (clean.field_mask & kImgMetaCubeArray)
                prev.is_cube_array = clean.is_cube_array;
            if (clean.field_mask & kImgMetaDescType)
                prev.desc_type = clean.desc_type;
            prev.field_mask |= clean.field_mask;
            continue;
        }
        facts[write++] = clean;
    }
    facts.resize(write);
    return write != 0;
}

bool canonicalize_user_data_const_facts(std::vector<UserDataConstFact>& facts) noexcept {
    if (facts.empty())
        return true;
    if (facts.size() > 1u && !std::is_sorted(facts.begin(), facts.end()))
        std::sort(facts.begin(), facts.end());
    size_t write = 0;
    size_t i = 0;
    while (i < facts.size()) {
        const uint32_t rd = facts[i].root_dword;
        if (rd >= kMaxUserDataConstRootDword)
            return false;
        uint32_t seen = 0u, val = 0u, conflict = 0u;
        while (i < facts.size() && facts[i].root_dword == rd) {
            const uint32_t m = facts[i].known_mask;
            if (m == 0u)
                return false;
            const uint32_t v = facts[i].known_value & m;
            conflict |= (seen & m) & (val ^ v);
            val |= v;
            seen |= m;
            ++i;
        }
        if (conflict != 0u)
            return false;
        const uint32_t eff_mask = seen;
        if (eff_mask == 0u)
            return false;
        facts[write++] = {rd, eff_mask, val & eff_mask};
    }
    facts.resize(write);
    return write != 0;
}

bool user_data_consts_match_live(const std::vector<UserDataConstFact>& facts, uint32_t live_const_mask,
                                 const uint32_t live_values[kMaxRootArgumentDwords]) noexcept {
    for (const UserDataConstFact& f : facts) {
        if (f.root_dword >= kMaxRootArgumentDwords || ((live_const_mask >> f.root_dword) & 1u) == 0u)
            return false;
        if ((live_values[f.root_dword] & f.known_mask) != f.known_value)
            return false;
    }
    return true;
}

uint32_t user_data_consts_mask(const std::vector<UserDataConstFact>& facts) noexcept {
    uint32_t mask = 0;
    for (const UserDataConstFact& f : facts)
        if (f.root_dword < kMaxRootArgumentDwords && f.known_mask != 0u)
            mask |= (1u << f.root_dword);
    return mask;
}

bool canonicalize_pgo_facts(PgoSpecFacts& facts) noexcept {
    if (!canonicalize_image_class_facts(facts.image_classes))
        return false;
    if (!canonicalize_buffer_meta_facts(facts.buffer_meta))
        return false;
    if (!canonicalize_image_meta_facts(facts.image_meta))
        return false;
    if (!canonicalize_user_data_const_facts(facts.user_data_consts))
        return false;
    return !facts.empty();
}

GplCache::PgoState::StageRecipeKey pgo_stage_recipe_key(const GplCache::PgoState::PgoPsoRecord& rec) noexcept {
    return {rec.is_compute, rec.stage_hash, rec.is_compute ? false : rec.base_fsk.dual_src_blend,
            rec.is_compute ? uint8_t(0) : rec.base_fsk.full_precision_rt_mask};
}

StoreKey pgo_store_any_marker_key(uint64_t translator_version) noexcept {
    return {mix2(0x50474f414e593031ull, translator_version),
            mix2(0x70676f5f616e795full, translator_version * 0x9e3779b97f4a7c15ull)};
}

StoreKey pgo_stage_marker_key(bool is_compute, uint64_t stage_hash, uint64_t translator_version) noexcept {
    const DiagConfig& diag = runtime_config().vk.diag;
    uint64_t eff_ver = translator_version;
    if (diag.shader_override && diag.shader_override_scoped && diag.shader_is_overridden(stage_hash)) {
        const uint64_t ov = stage_override_digest(stage_hash, /*batched=*/false);
        eff_ver = ov ? mix2(translator_version ^ 0x50474f4f56443031ull, ov) : runtime_config().translator_version;
    }
    eff_ver = mix_code_patches(eff_ver, stage_hash); // a patched program's facts are its own (as its store keys)
    const uint64_t tag = uint64_t(is_compute ? 1u : 0u) << 8;
    return {mix2(mix2(0x50474f5354473031ull, stage_hash), eff_ver ^ (tag << 48)),
            mix2(mix2(0x70676f5f7374675full, stage_hash ^ (tag * 0x517cc1b727220a95ull)), eff_ver)};
}

void pgo_mark_store_stage(PipelineBinaryStore* store, bool is_compute, uint64_t stage_hash,
                          const StoreKey& content_key) {
    if (!store || !stage_hash || (content_key.lo == 0 && content_key.hi == 0))
        return;
    const uint64_t tver = store_active_epoch_version(runtime_config());
    const StoreKey any_key = pgo_store_any_marker_key(tver);
    if (!store->contains_alias(any_key))
        (void)store->put_alias(any_key, content_key);
    const StoreKey stg_key = pgo_stage_marker_key(is_compute, stage_hash, tver);
    if (!store->contains_alias(stg_key))
        (void)store->put_alias(stg_key, content_key);
}

void pgo_recompute_active_work_locked(GplCache::PgoState& pgo) noexcept {
    const bool active = pgo.stage_stats != nullptr || !pgo.witness_out.empty() || !pgo.restore_only ||
                        pgo.profile_entries.load(std::memory_order_relaxed) > 0 ||
                        pgo.store_has_pgo.load(std::memory_order_relaxed) ||
                        pgo.variant_count.load(std::memory_order_relaxed) > 0;
    pgo.active_work.store(active, std::memory_order_release);
}

static bool entry_may_have_root_consts(const PipelineEntry* entry) noexcept {
    if (!entry || !entry->own_root_layout)
        return true; // unknown own layout (e.g. graphics or synthetic test): check bound RootBinder at dispatch/draw
    for (const RootParameterLayout& p : entry->own_root_layout->parameters)
        if (p.parameter_type == 1 && p.constants.num_32bit_values > 0)
            return true;
    return false;
}

static bool pgo_entry_eligible_locked(const XsDevice* dev, const GplCache::PgoState& pgo,
                                      const GplCache::PgoState::PgoPsoRecord& rec) {
    if (pgo.stage_stats != nullptr || !pgo.witness_out.empty())
        return true;
    const bool user_const_eligible = pgo_user_data_const_enabled(dev) && rec.may_have_root_consts;
    if (rec.recipe_probed && (!rec.recipe || rec.recipe->empty()) && !user_const_eligible)
        return false;
    if (rec.has_variants)
        return true;
    const bool in_profile = pgo.has_profile(rec.is_compute, rec.stage_hash);
    if (!pgo.restore_only)
        return in_profile || !pgo_profile_only_locked(pgo);
    const PipelineBinaryStore* store = (dev && dev->ctx) ? dev->ctx->binary_store() : nullptr;
    if (!store)
        return false;
    const uint64_t tver = store_active_epoch_version(runtime_config());
    if (pgo.store_has_pgo.load(std::memory_order_relaxed) &&
        store->contains_alias(pgo_stage_marker_key(rec.is_compute, rec.stage_hash, tver)))
        return true;
    if (!in_profile)
        return false;
    // Under restore_only, only mark a profiled stage eligible if at least one of its <= kMaxVariantsPerStage
    // profiled fact sets actually exists in `store` (handles pre-marker stores while bypassing witness capture on
    // profiled stages that have no warm binary for the current translator version/mode).
    if (!rec.is_compute && !rec.use_gpl)
        return false;
    const auto pit = pgo.profile_facts[rec.is_compute].find(rec.stage_hash);
    if (pit == pgo.profile_facts[rec.is_compute].end())
        return false;
    for (const PgoSpecFacts& pf : pit->second) {
        const StoreKey akey =
            rec.is_compute
                ? compute_aliases(store_key_compute_with_facts(rec.stage_hash, rec.bytecode.size(), pf), rec.stage_hash)
                      .active
                : fs_aliases(pgo_fs_key(rec.base_fsk, pf), dev->ctx->vrs()).active;
        if (store->contains_alias(akey))
            return true;
    }
    return false;
}

void pgo_publish_entry_state_locked(const XsDevice* dev, GplCache::PgoState& pgo, const PipelineEntry* entry,
                                    const GplCache::PgoState::PgoPsoRecord& rec) {
    if (!entry)
        return;
    auto* pe = const_cast<PipelineEntry*>(entry);
    pe->pgo_stage_hash.store(rec.stage_hash, std::memory_order_relaxed);
    pe->pgo_eligible.store(pgo_entry_eligible_locked(dev, pgo, rec) ? 1u : 0u, std::memory_order_release);
}

void pgo_refresh_all_entries_locked(XsDevice* dev, GplCache::PgoState& pgo) {
    for (auto& [pe, prec] : pgo.psos) {
        if (!pe || !prec)
            continue;
        pgo_publish_entry_state_locked(dev, pgo, pe, *prec);
    }
}

GplCache::PgoState* ensure_pgo_state(XsDevice* dev) {
    if (!dev)
        return nullptr;
    if (GplCache* gpl = dev->gpl_cache) {
        if (GplCache::PgoState* pgo = gpl->pgo.load(std::memory_order_acquire))
            return pgo;
    }
    GplCache* gpl = &ensure_gpl_cache(dev);
    std::call_once(gpl->pgo_once, [&] {
        auto& state = gpl->pgo_owner;
        state = std::make_unique<GplCache::PgoState>();
        const PgoConfig& cfg = dev->ctx ? dev->ctx->config().pgo : runtime_config().vk.pgo;
        state->restore_only = cfg.restore_only;
        state->online_admit = cfg.online_admit;
        if (cfg.admit_threshold)
            state->online_admit_threshold = cfg.admit_threshold;
        if (cfg.log_stages)
            state->stage_stats = std::make_unique<GplCache::PgoState::StageStatsMap>();
        if (dev->ctx) {
            if (const PipelineBinaryStore* store = dev->ctx->binary_store()) {
                const uint64_t tver = store_active_epoch_version(runtime_config());
                if (store->contains_alias(pgo_store_any_marker_key(tver)))
                    state->store_has_pgo.store(true, std::memory_order_relaxed);
            }
        }
        state->witness_out = cfg.witness_out;
        if (!cfg.witness_in.empty())
            (void)pgo_load_profile_into(dev, *state, cfg.witness_in);
        pgo_recompute_active_work_locked(*state);
        gpl->pgo.store(state.get(), std::memory_order_release);
    });
    return gpl->pgo_owner.get();
}

VkPipeline pgo_build_specialized_compute(XsDevice* dev, const ShaderProgramRef& program, std::string_view name,
                                         const PgoSpecFacts& facts, bool restore_only, uint64_t* out_spirv_hash) {
    if (out_spirv_hash)
        *out_spirv_hash = 0;
    if (!program.present() || __builtin_expect(is_program_passed_over(program.hash_fnv1a), 0))
        return VK_NULL_HANDLE;
    PipelineBinaryStore* store = dev->ctx->binary_store();
    const StoreKey cs_skey = store_key_compute_with_facts(program.hash_fnv1a, program.size_bytes, facts);
    const auto cs_keys = compute_aliases(cs_skey, program.hash_fnv1a);
    const StoreKey cs_akey = cs_keys.active;
    if (store) {
        std::vector<uint8_t> sc_bytes;
        std::vector<PipelineBinaryBlob> blobs;
        ComputeSidecar sc;
        if (store->lookup_alias(cs_akey, sc_bytes, blobs) && decode_compute_sidecar(sc_bytes, sc) &&
            sc.pgo_facts == facts && reinstall_literal_samplers(dev, sc.samplers)) {
            ComputeBinaryRestoreDesc rdesc{sc.full_subgroups, sc.required_subgroup_size, &sc.specialisation};
            rdesc.native_v1 = sc.native_abi;
            std::string why;
            const VkPipeline restored = dev->ctx->restore_heap_compute_pipeline(rdesc, blobs, why);
            if (restored) {
                guard_sw_bvh_fallback_under_elision(dev->ctx, sc.sw_bvh_fallback, program.hash_fnv1a, sc.program_id,
                                                    "CS");
                remember_fault_program(sc.program_id, program.hash_fnv1a);
                return restored;
            }
        }
    }
    if (restore_only)
        return VK_NULL_HANDLE;
    std::vector<RecordedLiteralSampler> recorded_samplers;
    ProgramTranslation t;
    TranslationContext tc = make_translation_context(dev, store ? &recorded_samplers : nullptr);
    tc.stage = ProgramStage::Compute;
    tc.user_data_consts = facts.user_data_consts;
    if (!find_translation(program.hash_fnv1a, program.guest_ptr, program.size_bytes, tc, t))
        return VK_NULL_HANDLE;
    if (t.stage != ProgramStage::Compute ||
        (t.needs_uniform_control_flow && !dev->ctx->supports_uniform_control_flow()) ||
        (t.needs_image_int64_atomics && !dev->ctx->supports_image_int64_atomics()))
        return VK_NULL_HANDLE;
    guard_sw_bvh_fallback_under_elision(dev->ctx, t.sw_bvh_fallback, program.hash_fnv1a, t.program_id, "CS");
    StoreKey cs_ckey{};
    if (store) {
        cs_ckey = content_key_compute(t, recorded_samplers, &facts);
        std::vector<uint8_t> sc_bytes;
        std::vector<PipelineBinaryBlob> blobs;
        ComputeSidecar sc;
        if (store->lookup(cs_ckey, sc_bytes, blobs) && decode_compute_sidecar(sc_bytes, sc) && sc.pgo_facts == facts &&
            reinstall_literal_samplers(dev, sc.samplers)) {
            ComputeBinaryRestoreDesc rdesc{sc.full_subgroups, sc.required_subgroup_size, &sc.specialisation};
            rdesc.native_v1 = sc.native_abi;
            std::string why;
            const VkPipeline restored = dev->ctx->restore_heap_compute_pipeline(rdesc, blobs, why);
            if (restored) {
                remember_fault_program(t.program_id, program.hash_fnv1a);
                if (out_spirv_hash)
                    *out_spirv_hash = fnv1a(t.spirv.data(), t.spirv.size() * 4);
                (void)cs_keys.put(*store, cs_ckey);
                if (!facts.empty())
                    pgo_mark_store_stage(store, /*is_compute=*/true, program.hash_fnv1a, cs_ckey);
                return restored;
            }
        }
    }
    std::string why;
    std::vector<PipelineBinaryBlob> captured;
    const std::string cname = std::string(name) + " [pgo]";
    const VkPipeline pipe =
        dev->ctx->create_heap_compute_pipeline(t, why, dev->vk_cache, cname, nullptr, store ? &captured : nullptr);
    if (!pipe)
        return VK_NULL_HANDLE;
    if (out_spirv_hash)
        *out_spirv_hash = fnv1a(t.spirv.data(), t.spirv.size() * 4);
    if (store && !captured.empty()) {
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
        sc_out.declared_buffer_slots = t.declared_buffer_slots;
        sc_out.pgo_recipe = recipe_from_translation(t);
        sc_out.pgo_facts = facts;
        sc_out.rt_use = spirv_uses_ray_query(t.spirv);
        sc_out.image_use = spirv_uses_images(t.spirv);
        sc_out.mem_access_known = true;
        sc_out.has_global_store = t.has_global_store;
        sc_out.all_addresses_from_descriptors = t.all_addresses_from_descriptors;
        sc_out.sw_bvh_fallback = t.sw_bvh_fallback;
        sc_out.has_pgo_section = true;
        SidecarWriter sw;
        encode_compute_sidecar(sc_out, sw);
        if (store->put(cs_ckey, sw.data(), sw.size(), captured, false)) {
            (void)cs_keys.put(*store, cs_ckey);
            if (!facts.empty())
                pgo_mark_store_stage(store, /*is_compute=*/true, program.hash_fnv1a, cs_ckey);
        }
    }
    return pipe;
}

GplCache::FsKey pgo_fs_key(const GplCache::FsKey& base, const PgoSpecFacts& facts) {
    GplCache::FsKey spec_fsk = base;
    spec_fsk.user_data_consts = facts.user_data_consts;
    return spec_fsk;
}

void pgo_build_fragment_library(XsDevice* dev, const ShaderProgramRef& program, std::string_view name,
                                const PgoSpecFacts& facts, const GplCache::FsKey& spec_fsk, GplCache::FsSlot& slot,
                                bool restore_only) {
    PipelineBinaryStore* store = dev->ctx->binary_store();
    const StoreKey fs_skey = store_key_fs(spec_fsk);
    const auto fs_keys = fs_aliases(spec_fsk, dev->ctx->vrs());
    const StoreKey fs_akey = fs_keys.active;
    slot.store_key = fs_skey;
    slot.fsk = spec_fsk;
    slot.min_sample_shading = std::bit_cast<float>(spec_fsk.min_sample_shading_bits);
    if (__builtin_expect(is_program_passed_over(program.hash_fnv1a), 0))
        return;
    GplFragmentShaderDesc fsd{};
    fsd.has_stage = true;
    fsd.samples = spec_fsk.samples;
    fsd.sample_shading = spec_fsk.sample_shading;
    fsd.min_sample_shading = slot.min_sample_shading;
    if (store) {
        std::vector<uint8_t> sc_bytes;
        std::vector<PipelineBinaryBlob> blobs;
        FsSidecar sc;
        if (store->lookup_alias(fs_akey, sc_bytes, blobs) && decode_fs_sidecar(sc_bytes, sc) && sc.pgo_facts == facts &&
            reinstall_literal_samplers(dev, sc.samplers)) {
            fsd.stage = {VK_SHADER_STAGE_FRAGMENT_BIT, nullptr, &sc.specialisation, false, 0};
            fsd.stage.native_v1 = sc.native_abi;
            std::string rwhy;
            const VkPipeline restored = dev->ctx->restore_gpl_fragment_shader(fsd, blobs, rwhy);
            if (restored) {
                guard_sw_bvh_fallback_under_elision(dev->ctx, sc.sw_bvh_fallback, program.hash_fnv1a, sc.program_id,
                                                    "PS");
                remember_fault_program(sc.program_id, program.hash_fnv1a);
                slot.rt_use.store(sc.rt_use, std::memory_order_release);
                slot.declared_buffer_slots = std::move(sc.declared_buffer_slots);
                slot.pgo_recipe = std::move(sc.pgo_recipe);
                if (sc.has_input_words)
                    slot.publish_input_words(sc.input_words);
                slot.lib = restored;
                slot.persisted = true;
                return;
            }
        }
    }
    if (restore_only)
        return;
    std::vector<RecordedLiteralSampler> recorded_samplers;
    ProgramTranslation tps;
    TranslationContext tc = make_translation_context(dev, store ? &recorded_samplers : nullptr);
    tc.stage = ProgramStage::Pixel;
    tc.dual_src_blend = spec_fsk.dual_src_blend;
    tc.full_precision_rt_mask = spec_fsk.full_precision_rt_mask;
    tc.user_data_consts = facts.user_data_consts;
    if (!find_translation(program.hash_fnv1a, program.guest_ptr, program.size_bytes, tc, tps))
        return;
    if (tps.stage != ProgramStage::Pixel ||
        (tps.needs_uniform_control_flow && !dev->ctx->supports_uniform_control_flow()) ||
        (tps.needs_image_int64_atomics && !dev->ctx->supports_image_int64_atomics()) ||
        tps.launch != LaunchLayout::RootRegisters)
        return;
    guard_sw_bvh_fallback_under_elision(dev->ctx, tps.sw_bvh_fallback, program.hash_fnv1a, tps.program_id, "PS");
    fsd.stage = {VK_SHADER_STAGE_FRAGMENT_BIT, &tps.spirv, &tps.specialisation, false,
                 graphics_required_subgroup(ProgramStage::Pixel, tps)};
    fsd.stage.native_v1 = tps.native_abi;
    const PipelineRtUse fs_rt_use = spirv_uses_ray_query(tps.spirv);
    StoreKey fs_ckey{};
    if (store) {
        fs_ckey = content_key_fs(spec_fsk, tps, recorded_samplers, dev->ctx->vrs());
        std::vector<uint8_t> sc_bytes;
        std::vector<PipelineBinaryBlob> blobs;
        FsSidecar sc;
        if (store->lookup(fs_ckey, sc_bytes, blobs) && decode_fs_sidecar(sc_bytes, sc) && sc.pgo_facts == facts &&
            reinstall_literal_samplers(dev, sc.samplers)) {
            GplFragmentShaderDesc rfsd = fsd;
            rfsd.stage = {VK_SHADER_STAGE_FRAGMENT_BIT, nullptr, &sc.specialisation, false, 0};
            rfsd.stage.native_v1 = sc.native_abi;
            std::string rwhy;
            const VkPipeline restored = dev->ctx->restore_gpl_fragment_shader(rfsd, blobs, rwhy);
            if (restored) {
                remember_fault_program(tps.program_id, program.hash_fnv1a);
                (void)fs_keys.put(*store, fs_ckey);
                if (!facts.empty())
                    pgo_mark_store_stage(store, /*is_compute=*/false, program.hash_fnv1a, fs_ckey);
                upgrade_fs_sidecar_input_words(dev, fs_ckey, sc, tps);
                slot.publish_input_words(tps.input_words);
                slot.rt_use.store(fs_rt_use, std::memory_order_release);
                slot.declared_buffer_slots = std::move(tps.declared_buffer_slots);
                slot.pgo_recipe = recipe_from_translation(tps);
                slot.lib = restored;
                slot.persisted = true;
                return;
            }
        }
    }
    std::string cwhy;
    std::vector<PipelineBinaryBlob> captured;
    const std::string cname = std::string(name) + " [pgo]";
    slot.lib =
        dev->ctx->create_gpl_fragment_shader(fsd, cwhy, dev->vk_cache, nullptr, cname, store ? &captured : nullptr);
    if (!slot.lib) {
        slot.refusal = cwhy;
        return;
    }
    slot.rt_use.store(fs_rt_use, std::memory_order_release);
    slot.pgo_recipe = recipe_from_translation(tps);
    slot.publish_input_words(tps.input_words);
    if (store && !captured.empty()) {
        const FsSidecar sc_out =
            fs_sidecar_of(tps, std::move(recorded_samplers), slot.pgo_recipe, facts, fs_rt_use, true);
        SidecarWriter sw;
        encode_fs_sidecar(sc_out, sw);
        if (store->put(fs_ckey, sw.data(), sw.size(), captured, false)) {
            slot.persisted = fs_keys.put(*store, fs_ckey);
            if (!facts.empty())
                pgo_mark_store_stage(store, /*is_compute=*/false, program.hash_fnv1a, fs_ckey);
        }
    }
    slot.declared_buffer_slots = std::move(tps.declared_buffer_slots);
}

void pgo_build_specialized_graphics_gpl(XsDevice* dev, const GplCache::PgoState::PgoPsoRecord& rec,
                                        const PgoSpecFacts& facts, SpecializedPipelineHolder*& out_holder,
                                        bool restore_only) {
    out_holder = nullptr;
    if (!dev || !dev->gpl_cache || rec.bytecode.empty() || !rec.base_pr_slot || !rec.base_pr_slot->lib || !rec.fo_lib ||
        (!rec.mesh && !rec.vi_lib))
        return;
    GplCache& gpl = *dev->gpl_cache;
    const auto spec_fsk = pgo_fs_key(rec.base_fsk, facts);
    auto spec_fs_slot = gpl.fs.get_or_add(spec_fsk);
    std::call_once(spec_fs_slot->built, [&] {
        pgo_build_fragment_library(dev, rec.program(), rec.identity, facts, spec_fsk, *spec_fs_slot, restore_only);
    });
    if (!spec_fs_slot->lib)
        return;
    // A pruned pre-rasterisation library writes only the words the base fragment libraries load: the specialized one
    // must load no other (else the variant fails and the generic pipeline stays).
    if (!fragment_reads_within(dev, rec.base_prk, spec_fsk, rec.program()))
        return;
    VkPipeline libs[4];
    uint32_t lib_count = 0;
    if (!rec.mesh)
        libs[lib_count++] = rec.vi_lib;
    libs[lib_count++] = rec.base_pr_slot->lib;
    libs[lib_count++] = spec_fs_slot->lib;
    libs[lib_count++] = rec.fo_lib;
    std::string lwhy;
    const VkPipeline linked = dev->ctx->link_gpl_pipeline(libs, lib_count, lwhy);
    if (!linked)
        return;
    out_holder = new SpecializedPipelineHolder(dev->ctx->device(), linked, rec.base_pr_slot, spec_fs_slot);
}

static VkPipeline build_non_gpl_pgo_pipeline(XsDevice* dev, const GplCache::PgoState::PgoPsoRecord& rec,
                                             const PgoSpecFacts& facts) {
    const GraphicsPipelineDesc& desc = rec.non_gpl_desc;
    TranslationContext tc = make_translation_context(dev);
    struct Named {
        const ShaderProgramRef* ref;
        ProgramStage stage;
        VkShaderStageFlagBits vk;
        int bytes_idx;
    };
    const Named order[5] = {rec.mesh ? Named{&desc.ms, ProgramStage::Mesh, VK_SHADER_STAGE_MESH_BIT_EXT, 0}
                                     : Named{&desc.vs, ProgramStage::Vertex, VK_SHADER_STAGE_VERTEX_BIT, 0},
                            {&desc.hs, ProgramStage::Hull, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, 1},
                            {&desc.ds, ProgramStage::Domain, VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, 2},
                            {&desc.gs, ProgramStage::Geometry, VK_SHADER_STAGE_GEOMETRY_BIT, 3},
                            {&desc.ps, ProgramStage::Pixel, VK_SHADER_STAGE_FRAGMENT_BIT, 4}};
    ProgramTranslation t[5];
    HeapGraphicsPipeline p{};
    p.mesh = rec.mesh;
    p.desc = &desc;
    for (int i = 0; i < 5; ++i) {
        const Named& n = order[i];
        if (!n.ref->present() || rec.non_gpl_stage_bytes[n.bytes_idx].empty())
            continue;
        configure_stage_translation(tc, n.stage, vertex_translation_payload(rec.mesh, desc.gs.present()),
                                    rec.rect_list);
        tc.dual_src_blend = n.stage == ProgramStage::Pixel && blends_dual_source(desc);
        tc.full_precision_rt_mask = n.stage == ProgramStage::Pixel ? full_precision_rt_mask(desc) : uint8_t(0);
        if (n.stage == ProgramStage::Pixel)
            tc.user_data_consts = facts.user_data_consts;
        if (!find_translation(n.ref->hash_fnv1a, rec.non_gpl_stage_bytes[n.bytes_idx].data(),
                              rec.non_gpl_stage_bytes[n.bytes_idx].size(), tc, t[i]))
            return VK_NULL_HANDLE;
        if (t[i].stage != n.stage || t[i].launch != LaunchLayout::RootRegisters)
            return VK_NULL_HANDLE;
        p.stages[p.stage_count++] = {n.vk,
                                     &t[i].spirv,
                                     &t[i].specialisation,
                                     n.stage == ProgramStage::Mesh && t[i].full_subgroups,
                                     graphics_required_subgroup(n.stage, t[i]),
                                     t[i].native_abi};
        if (tc.rect_list_stage) {
            if (t[i].rect_stage.empty())
                return VK_NULL_HANDLE;
            p.stages[p.stage_count++] = {
                VK_SHADER_STAGE_GEOMETRY_BIT, &t[i].rect_stage, nullptr, false, 0, t[i].native_abi};
        }
    }
    std::string why;
    if (!rec.mesh) {
        uint32_t bindings_used = 0;
        vertex_input_for(desc.input_elements, t[0].inputs, p.bindings, p.attributes, bindings_used, why);
        if (!why.empty())
            return VK_NULL_HANDLE;
        p.topology = desc.d3d_topology_type == 1   ? VK_PRIMITIVE_TOPOLOGY_POINT_LIST
                     : desc.d3d_topology_type == 2 ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST
                                                   : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    }
    return dev->ctx->create_heap_graphics_pipeline(p, why, dev->vk_cache, nullptr, rec.identity + " [pgo]");
}

void pgo_build_specialized_graphics_non_gpl(XsDevice* dev, const GplCache::PgoState::PgoPsoRecord& rec,
                                            const PgoSpecFacts& facts, SpecializedPipelineHolder*& out_holder) {
    out_holder = nullptr;
    if (!dev || !dev->ctx)
        return;
    if (const VkPipeline pipe = build_non_gpl_pgo_pipeline(dev, rec, facts))
        out_holder = new SpecializedPipelineHolder(dev->ctx->device(), pipe);
}

static PipelineJobOutcome pgo_execute_job(XsDevice* dev, GplCache::PgoState& pgo, GplCache::PgoState::Job& job,
                                          bool count_cold) {
    if (count_cold)
        pgo.pending_cold_jobs.fetch_sub(1, std::memory_order_relaxed);

    {
        std::shared_lock lk(pgo.mu);
        if (pgo.stop_worker)
            return PipelineJobOutcome::Completed;
    }

    SpecializedPipelineHolder* built_holder = nullptr;
    if (job.rec) {
        if (job.rec->is_compute) {
            uint64_t spv_hash = 0;
            if (VkPipeline pipeline = pgo_build_specialized_compute(dev, job.rec->program(), job.rec->identity,
                                                                    job.facts, pgo.restore_only, &spv_hash)) {
                built_holder = new SpecializedPipelineHolder(dev->ctx->device(), pipeline, nullptr, nullptr, spv_hash);
            }
        } else if (job.rec->use_gpl)
            pgo_build_specialized_graphics_gpl(dev, *job.rec, job.facts, built_holder, pgo.restore_only);
        else
            pgo_build_specialized_graphics_non_gpl(dev, *job.rec, job.facts, built_holder);
    }

    std::lock_guard lk(pgo.mu);
    if (pgo.stop_worker) {
        if (built_holder)
            built_holder->release();
        return PipelineJobOutcome::Completed;
    }
    const GplCache::PgoState::VariantKey vk{job.entry, job.witness_id};
    auto it = pgo.variants.find(vk);
    if (it == pgo.variants.end()) {
        if (built_holder)
            built_holder->release();
        return PipelineJobOutcome::Completed;
    }
    if (built_holder) {
        if (it->second.holder)
            it->second.holder->release();
        it->second.holder = built_holder;
        it->second.status = GplCache::PgoState::VariantStatus::Ready;
        it->second.backoff_remaining = 0;
        if (!job.facts.user_data_consts.empty()) {
            pgo.user_const_built.fetch_add(1, std::memory_order_relaxed);
            if (auto rit = pgo.psos.find(job.entry); rit != pgo.psos.end() && rit->second) {
                auto& rw = rit->second->ready_const_wids;
                if (std::find(rw.begin(), rw.end(), job.witness_id) == rw.end())
                    rw.push_back(job.witness_id);
            }
        }
        if (pgo.stage_stats)
            ++(*pgo.stage_stats)[job.rec->stage_hash].built;
        pgo.built.fetch_add(1, std::memory_order_relaxed);
        return PipelineJobOutcome::Completed;
    }
    it->second.status = GplCache::PgoState::VariantStatus::Failed;
    ++it->second.failed_attempts;
    it->second.backoff_remaining = GplCache::PgoState::kFailureBackoffDraws;
    pgo.build_failures.fetch_add(1, std::memory_order_relaxed);
    return PipelineJobOutcome::Retryable;
}

bool pgo_submit_scheduler_job(XsDevice* dev, GplCache::PgoState& pgo, GplCache::PgoState::Job job, bool warm_restore,
                              bool count_cold) {
    if (!dev || !dev->gpl_cache)
        return false;
    PipelineJobKey jkey{};
    uint64_t tag = 0;
    std::string label;
    { // Key by monotonic non-reused PipelineEntry::unique_id (never raw pointer) and return Completed so
        // PipelineScheduler::done_keys_ never retains per-variant keys unboundedly or skips recreated entries.
        jkey = {job.entry ? job.entry->unique_id : 0ull, uint64_t(job.witness_id), PipelineJobKind::PgoVariant};
        tag = job.rec ? job.rec->stage_hash : 0ull;
        if (job.rec)
            label = job.rec->identity;
    }
    const PipelineJobPriority prio = warm_restore ? PipelineJobPriority::Prewarm : PipelineJobPriority::Upgrade;
    const uint64_t weight = warm_restore ? 0ull : (job.rec ? uint64_t(job.rec->bytecode.size()) : 0ull);
    if (count_cold)
        pgo.pending_cold_jobs.fetch_add(1, std::memory_order_relaxed);
    auto shared_job = std::make_shared<GplCache::PgoState::Job>(std::move(job));
    const PipelineSubmitResult sr = dev->gpl_cache->scheduler.submit(
        jkey, prio,
        [dev, &pgo, shared_job = std::move(shared_job), count_cold]() -> PipelineJobOutcome {
            return pgo_execute_job(dev, pgo, *shared_job, count_cold);
        },
        tag, std::move(label), weight);
    if (sr != PipelineSubmitResult::Enqueued) {
        if (count_cold)
            pgo.pending_cold_jobs.fetch_sub(1, std::memory_order_relaxed);
        return sr == PipelineSubmitResult::Promoted || sr == PipelineSubmitResult::Deduplicated;
    }
    return true;
}

// When an offline witness file (PgoConfig::witness_in) is loaded, restrict live PGO variant specialization strictly to
// profiled stages unless PgoConfig::online_admit explicitly opts into live discovery. Prevents cutscene/new-scene
// shader storms from triggering hundreds of live CPU translations + Vulkan compiles on pgo-spec (which contend on the
// driver's global compiler lock and cause 100-250 ms frame stalls).
bool pgo_profile_only_locked(const GplCache::PgoState& pgo) noexcept {
    return (!pgo.profile_facts[0].empty() || !pgo.profile_facts[1].empty()) && !pgo.online_admit;
}

void pgo_register_compute_pso(XsDevice* dev, const PipelineEntry* entry, uint64_t cs_hash, const void* guest_ptr,
                              uint64_t cs_size, const std::string& identity, const PgoStageRecipe& recipe,
                              bool pgo_known, const StoreKey& alias_key) {
    // Overrides use the base shader's binding recipe. A PGO variant could change that recipe and run stock SPIR-V.
    if (!dev || !entry || (dev->ctx && dev->ctx->config().diag.shader_is_overridden(cs_hash)))
        return;
    GplCache::PgoState* pgo = ensure_pgo_state(dev);
    std::lock_guard lk(pgo->mu);
    auto& rec = pgo->psos[entry];
    if (!rec)
        rec = std::make_shared<GplCache::PgoState::PgoPsoRecord>();
    rec->is_compute = true;
    rec->may_have_root_consts = entry_may_have_root_consts(entry);
    rec->pso_hash = entry->hash;
    rec->stage_hash = cs_hash;
    rec->identity = identity;
    rec->base_alias_key = alias_key;
    if (guest_ptr && cs_size > 0 && rec->bytecode.empty()) {
        const auto* b = static_cast<const uint8_t*>(guest_ptr);
        rec->bytecode.assign(b, b + cs_size);
    }
    const auto skey = pgo_stage_recipe_key(*rec);
    if (pgo_known) {
        auto shared_recipe = std::make_shared<const PgoStageRecipe>(recipe);
        rec->recipe = shared_recipe;
        rec->recipe_probed = true;
        pgo->stage_recipes[skey] = std::move(shared_recipe);
    } else if (auto it = pgo->stage_recipes.find(skey); it != pgo->stage_recipes.end()) {
        rec->recipe = it->second;
        rec->recipe_probed = true;
    }
    pgo_publish_entry_state_locked(dev, *pgo, entry, *rec);
}

void pgo_update_compute_recipe(XsDevice* dev, const PipelineEntry* entry, const PgoStageRecipe& recipe,
                               bool pgo_known) {
    if (!dev || !dev->gpl_cache || !dev->gpl_cache->pgo || !entry)
        return;
    GplCache::PgoState& pgo = *dev->gpl_cache->pgo;
    std::lock_guard lk(pgo.mu);
    auto it = pgo.psos.find(entry);
    if (it == pgo.psos.end() || !it->second)
        return;
    auto& rec = it->second;
    const auto skey = pgo_stage_recipe_key(*rec);
    if (pgo_known) {
        auto shared_recipe = std::make_shared<const PgoStageRecipe>(recipe);
        rec->recipe = shared_recipe;
        rec->recipe_probed = true;
        pgo.stage_recipes[skey] = std::move(shared_recipe);
    }
    pgo_publish_entry_state_locked(dev, pgo, entry, *rec);
}

void pgo_register_graphics_gpl_pso(XsDevice* dev, const PipelineEntry* entry, const GraphicsPipelineDesc& desc,
                                   const GplCache::PrKey& prk, const GplCache::FsKey& fsk,
                                   std::shared_ptr<GplCache::PrSlot> pr_slot, std::shared_ptr<GplCache::FsSlot> fs_slot,
                                   VkPipeline vi_lib, VkPipeline fo_lib, bool mesh, const PgoStageRecipe& ps_recipe,
                                   bool pgo_known, const StoreKey& fs_alias_key) {
    // GPL reuses the base pre-raster library and specializes only the fragment shader.
    if (!dev || !entry || !desc.ps.present() ||
        (dev->ctx && dev->ctx->config().diag.shader_is_overridden(desc.ps.hash_fnv1a)))
        return;
    GplCache::PgoState* pgo = ensure_pgo_state(dev);
    std::lock_guard lk(pgo->mu);
    auto& rec = pgo->psos[entry];
    if (!rec)
        rec = std::make_shared<GplCache::PgoState::PgoPsoRecord>();
    rec->is_compute = false;
    rec->use_gpl = true;
    rec->may_have_root_consts = entry_may_have_root_consts(entry);
    rec->mesh = mesh;
    rec->rect_list = prk.rect_list;
    rec->pso_hash = entry->hash;
    rec->stage_hash = desc.ps.hash_fnv1a;
    rec->identity = entry->identity;
    rec->base_alias_key = fs_alias_key;
    rec->base_prk = prk;
    rec->base_fsk = fsk;
    rec->base_pr_slot = std::move(pr_slot);
    rec->base_fs_slot = std::move(fs_slot);
    rec->vi_lib = vi_lib;
    rec->fo_lib = fo_lib;
    if (desc.ps.guest_ptr && desc.ps.size_bytes > 0 && rec->bytecode.empty()) {
        const auto* b = static_cast<const uint8_t*>(desc.ps.guest_ptr);
        rec->bytecode.assign(b, b + desc.ps.size_bytes);
    }
    const auto skey = pgo_stage_recipe_key(*rec);
    if (pgo_known) {
        auto shared_recipe = std::make_shared<const PgoStageRecipe>(ps_recipe);
        rec->recipe = shared_recipe;
        rec->recipe_probed = true;
        pgo->stage_recipes[skey] = std::move(shared_recipe);
    } else if (auto it = pgo->stage_recipes.find(skey); it != pgo->stage_recipes.end()) {
        rec->recipe = it->second;
        rec->recipe_probed = true;
    }
    pgo_publish_entry_state_locked(dev, *pgo, entry, *rec);
}

void pgo_update_graphics_gpl_pso(XsDevice* dev, const PipelineEntry* entry, VkPipeline vi_lib,
                                 const std::shared_ptr<GplCache::PrSlot>& pr_slot, const PgoStageRecipe& ps_recipe,
                                 bool pgo_known) {
    if (!dev || !dev->gpl_cache || !dev->gpl_cache->pgo || !entry)
        return;
    GplCache::PgoState& pgo = *dev->gpl_cache->pgo;
    std::lock_guard lk(pgo.mu);
    auto it = pgo.psos.find(entry);
    if (it == pgo.psos.end() || !it->second)
        return;
    auto& rec = it->second;
    const bool new_vi = vi_lib && vi_lib != rec->vi_lib;
    const bool new_pr = pr_slot && pr_slot != rec->base_pr_slot;
    if (new_vi || new_pr) {
        // A variant build reads its job's record outside the lock: publish a changed copy rather than writing under
        // it (that build finishes on the old record; later jobs take this one).
        auto next = std::make_shared<GplCache::PgoState::PgoPsoRecord>(*rec);
        if (new_vi)
            next->vi_lib = vi_lib;
        if (new_pr) {
            next->base_pr_slot = pr_slot;
            next->base_prk = pr_slot->prk;
        }
        rec = std::move(next);
    }
    const auto skey = pgo_stage_recipe_key(*rec);
    if (pgo_known) {
        auto shared_recipe = std::make_shared<const PgoStageRecipe>(ps_recipe);
        rec->recipe = shared_recipe;
        rec->recipe_probed = true;
        pgo.stage_recipes[skey] = std::move(shared_recipe);
    }
    pgo_publish_entry_state_locked(dev, pgo, entry, *rec);
}

void pgo_register_graphics_non_gpl_pso(XsDevice* dev, const PipelineEntry* entry, const GraphicsPipelineDesc& desc,
                                       bool mesh, bool rect_list, const PgoStageRecipe& ps_recipe) {
    if (!dev || !entry || !desc.ps.present() ||
        (dev->ctx && dev->ctx->config().diag.shader_is_overridden(desc.ps.hash_fnv1a)))
        return;
    GplCache::PgoState* pgo = ensure_pgo_state(dev);
    std::lock_guard lk(pgo->mu);
    auto& rec = pgo->psos[entry];
    if (!rec)
        rec = std::make_shared<GplCache::PgoState::PgoPsoRecord>();
    rec->is_compute = false;
    rec->use_gpl = false;
    rec->may_have_root_consts = entry_may_have_root_consts(entry);
    rec->mesh = mesh;
    rec->rect_list = rect_list;
    rec->pso_hash = entry->hash;
    rec->stage_hash = desc.ps.hash_fnv1a;
    rec->identity = entry->identity;
    rec->non_gpl_desc = desc;
    const ShaderProgramRef* refs[5] = {mesh ? &desc.ms : &desc.vs, &desc.hs, &desc.ds, &desc.gs, &desc.ps};
    for (int i = 0; i < 5; ++i) {
        if (refs[i]->present() && refs[i]->guest_ptr && refs[i]->size_bytes > 0) {
            const auto* b = static_cast<const uint8_t*>(refs[i]->guest_ptr);
            rec->non_gpl_stage_bytes[i].assign(b, b + refs[i]->size_bytes);
        }
    }
    rec->bytecode = rec->non_gpl_stage_bytes[4];
    auto shared_recipe = std::make_shared<const PgoStageRecipe>(ps_recipe);
    rec->recipe = shared_recipe;
    rec->recipe_probed = true;
    pgo->stage_recipes[pgo_stage_recipe_key(*rec)] = std::move(shared_recipe);
    pgo_publish_entry_state_locked(dev, *pgo, entry, *rec);
}

void pgo_stop_workers(XsDevice* dev) {
    if (!dev || !dev->gpl_cache || !dev->gpl_cache->pgo)
        return;
    GplCache::PgoState& pgo = *dev->gpl_cache->pgo;
    {
        std::lock_guard lk(pgo.mu);
        pgo.stop_worker = true;
    }
    dev->gpl_cache->scheduler.stop();
}

void pgo_destroy_state(XsDevice* dev) {
    if (!dev || !dev->gpl_cache || !dev->gpl_cache->pgo)
        return;
    pgo_stop_workers(dev);
    log_pgo_stats(dev);
    GplCache::PgoState& pgo = *dev->gpl_cache->pgo;
    dev->gpl_cache->pgo.store(nullptr, std::memory_order_release);
    {
        std::lock_guard lk(pgo.mu);
        for (auto& [k, v] : pgo.variants) {
            if (v.holder) {
                v.holder->release();
                v.holder = nullptr;
            }
        }
        pgo.variants.clear();
        pgo.psos.clear();
        pgo.stage_recipes.clear();
        pgo.const_trackers[0].clear();
        pgo.const_trackers[1].clear();
        pgo.stage_admitted.clear();
        pgo.online_obs.clear();
    }
    dev->gpl_cache->pgo_owner.reset();
}

} // namespace pipeline_detail

} // namespace host::gfx
