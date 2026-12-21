#include "diag/diag.h"
#include "gfx/d3d12_pipelines_internal.h"
#include "os/file.h"
#include "os/thread.h"

namespace host::gfx {

using namespace pipeline_detail;

namespace pipeline_detail {

StoreKey prewarm_compute_alias_key(const StoreKey& key, uint64_t xlat_ver) noexcept {
    const auto& cfg = runtime_config();
    const DiagConfig& diag = cfg.vk.diag;
    if (diag.shader_override && diag.shader_override_scoped) {
        if (diag.shader_is_overridden(key.lo)) {
            (void)stage_override_digest(key.lo, /*batched=*/false);
            return compute_aliases(key, key.lo, /*batched=*/false).active;
        }
        const uint64_t batched_hash = key.lo ^ kStoreKindComputeBatchedLoTag;
        if (diag.shader_is_overridden(batched_hash)) {
            (void)stage_override_digest(batched_hash, /*batched=*/true);
            return compute_aliases(key, batched_hash, /*batched=*/true).active;
        }
        if (cfg.base_translator_version != 0)
            return alias_key_for(key, cfg.base_translator_version);
    }
    return alias_key_for(key, xlat_ver);
}

} // namespace pipeline_detail

namespace {

// The alias a draw looks a used library up under (pr_aliases / fs_aliases active), from its used record and the stages
// gpl_used_stages.bin stored for it. A library used before the file existed gets its stock alias, except that a generic
// fragment library's key leads with its pixel program hash (store_key_fs), which keeps an overridden program's alias.
StoreKey prewarm_library_alias_key(const GplCache& gpl, const GplManifestRecord& rec, bool vrs,
                                   bool* stages_known) noexcept {
    const StoreKey key{rec.key_lo, rec.key_hi};
    const auto it = gpl.gpl_library_stages.find(key);
    *stages_known = it != gpl.gpl_library_stages.end();
    if (*stages_known)
        return library_aliases(key, it->second, vrs).active;
    return library_aliases(key, rec.kind == 1 ? LibraryStages{key.lo} : LibraryStages{}, vrs).active;
}

// Loads gpl_used_stages.bin into gpl.gpl_library_stages and opens it for appending (a new file when absent or foreign).
void load_gpl_library_stages(GplCache& gpl, const std::string& path) {
    std::vector<uint8_t> f;
    if (FILE* fp = std::fopen(path.c_str(), "rb")) {
        std::fseek(fp, 0, SEEK_END);
        f.resize(size_t(std::max(0L, std::ftell(fp))));
        std::fseek(fp, 0, SEEK_SET);
        if (std::fread(f.data(), 1, f.size(), fp) != f.size())
            f.clear();
        std::fclose(fp);
    }
    ComputeManifestHeader hdr{};
    const bool valid =
        f.size() >= sizeof hdr && (std::memcpy(&hdr, f.data(), sizeof hdr),
                                   std::memcmp(hdr.magic, kGplStagesMagic, 8) == 0 && hdr.version == kGplStagesVersion);
    if (valid) {
        const size_t n = (f.size() - sizeof hdr) / sizeof(GplStagesRecord);
        for (size_t i = 0; i < n; ++i) {
            GplStagesRecord rec{};
            std::memcpy(&rec, f.data() + sizeof hdr + i * sizeof rec, sizeof rec);
            LibraryStages stages{};
            for (size_t s = 0; s < stages.size(); ++s)
                if (rec.present & (1u << s))
                    stages[s] = rec.stage_hash[s];
            gpl.gpl_library_stages.emplace(StoreKey{rec.key_lo, rec.key_hi}, stages);
        }
        std::error_code cut;
        if ((f.size() - sizeof hdr) % sizeof(GplStagesRecord)) // a torn tail: cut it off
            std::filesystem::resize_file(path, sizeof hdr + n * sizeof(GplStagesRecord), cut);
        gpl.gpl_stages_fd = cut ? os::kNoFd : os::open_append(path, false);
        return;
    }
    gpl.gpl_stages_fd = os::open_append(path, true);
    ComputeManifestHeader nh{};
    std::memcpy(nh.magic, kGplStagesMagic, 8);
    nh.version = kGplStagesVersion;
    if (gpl.gpl_stages_fd != os::kNoFd && !os::write_all(gpl.gpl_stages_fd, &nh, sizeof nh)) {
        os::close(gpl.gpl_stages_fd);
        gpl.gpl_stages_fd = os::kNoFd;
    }
}

} // namespace

void start_compute_prewarm(XsDevice* dev) {
    if (!dev || !dev->ctx)
        return;
    if (!runtime_config().prewarm_used_pipelines) {
        (void)ensure_gpl_cache(dev); // replay classifies its fragment sidecars concurrently
        return;
    }
    PipelineBinaryStore* store = dev->ctx->binary_store();
    if (!store || store->dir().empty())
        return;
    GplCache& gpl = ensure_gpl_cache(dev);
    // Prebuild host-owned Z-ROP depth lowering and indirect-arg prep pipelines ahead of play on the prewarm
    // scheduler (drained by drain_boot_compute_pipelines before Play; when no binary store is present, the boot drain
    // builds them directly before publishing boot_drain_done).
    gpl.scheduler.submit(PipelineJobKey{0x5a524f5050524557ull, 0ull, PipelineJobKind::UtilityPrebuild},
                         PipelineJobPriority::Prewarm, [dev, &gpl]() -> PipelineJobOutcome {
                             if (!gpl.stop_prewarm.load(std::memory_order_acquire))
                                 prebuild_device_utility_pipelines(dev->ctx);
                             return PipelineJobOutcome::Done;
                         });
    const std::string path = store->dir() + "/compute_used.bin";
    const std::string gpl_path =
        store->dir() + (prune_dead_exports_enabled() ? "/gpl_used_pruned.bin" : "/gpl_used.bin");
    struct PrewarmItem {
        uint32_t kind = 2; // 0 = PR, 1 = FS, 2 = CS
        GplManifestRecord rec{};
        StoreKey akey{};           // PR / FS: the alias the draw will claim it under (prewarm_library_alias_key)
        bool stages_known = false; // PR / FS: gpl_used_stages.bin named its stages
        bool descriptor_free = false;
    };
    std::vector<PrewarmItem> to_warm;
    const uint64_t xlat_ver = store_active_epoch_version(runtime_config());
    {
        std::lock_guard<std::mutex> mlk(gpl.manifest_mu);
        // The list of what the game used is kept whatever became of the store: its keys are the console's programs
        // (store_key_compute), which no translator or device change alters, and the ahead-of-time build reads it to
        // know what to build first.
        std::vector<uint8_t> f;
        if (FILE* fp = std::fopen(path.c_str(), "rb")) {
            std::fseek(fp, 0, SEEK_END);
            f.resize(size_t(std::max(0L, std::ftell(fp))));
            std::fseek(fp, 0, SEEK_SET);
            if (std::fread(f.data(), 1, f.size(), fp) != f.size())
                f.clear();
            std::fclose(fp);
        }
        ComputeManifestHeader hdr{};
        const bool valid = f.size() >= sizeof hdr && (std::memcpy(&hdr, f.data(), sizeof hdr),
                                                      std::memcmp(hdr.magic, kComputeManifestMagic, 8) == 0 &&
                                                          hdr.version == kComputeManifestVersion);
        if (valid) {
            const size_t n = (f.size() - sizeof hdr) / 16;
            for (size_t i = 0; i < n; ++i) {
                StoreKey k{};
                std::memcpy(&k.lo, f.data() + sizeof hdr + i * 16, 8);
                std::memcpy(&k.hi, f.data() + sizeof hdr + i * 16 + 8, 8);
                if (gpl.manifest_keys.insert(k).second &&
                    store->contains_alias(prewarm_compute_alias_key(k, xlat_ver))) {
                    PrewarmItem it{};
                    it.kind = 2;
                    it.rec.key_lo = k.lo;
                    it.rec.key_hi = k.hi;
                    to_warm.push_back(it);
                }
            }
            gpl.compute_manifest_seeded = !gpl.manifest_keys.empty();
            std::error_code cut;
            if ((f.size() - sizeof hdr) % 16) // a torn tail: cut it off
                std::filesystem::resize_file(path, sizeof hdr + n * 16, cut);
            gpl.manifest_fd = cut ? os::kNoFd : os::open_append(path, false);
        } else {
            gpl.manifest_fd = os::open_append(path, true);
            ComputeManifestHeader nh{};
            std::memcpy(nh.magic, kComputeManifestMagic, 8);
            nh.version = kComputeManifestVersion;
            if (gpl.manifest_fd != os::kNoFd && !os::write_all(gpl.manifest_fd, &nh, sizeof nh)) {
                os::close(gpl.manifest_fd);
                gpl.manifest_fd = os::kNoFd;
            }
        }
    }
    {
        std::lock_guard<std::mutex> glk(gpl.gpl_manifest_mu);
        load_gpl_library_stages(gpl, store->dir() + "/gpl_used_stages.bin");
        std::vector<uint8_t> f;
        bool loaded_from_gpl_path = false;
        auto read_manifest = [&](const std::string& p) {
            if (FILE* fp = std::fopen(p.c_str(), "rb")) {
                std::fseek(fp, 0, SEEK_END);
                f.resize(size_t(std::max(0L, std::ftell(fp))));
                std::fseek(fp, 0, SEEK_SET);
                if (std::fread(f.data(), 1, f.size(), fp) != f.size())
                    f.clear();
                std::fclose(fp);
            }
        };
        read_manifest(gpl_path);
        // A gpl_used_pruned.bin that names no library yet (the bare header an earlier pruned start opened) is no
        // list: seed from gpl_used.bin as on the first pruned start, as read_used_library_keys does.
        const bool names_library =
            !prune_dead_exports_enabled() || f.size() >= sizeof(ComputeManifestHeader) + sizeof(GplManifestRecord);
        if (!f.empty() && names_library) {
            loaded_from_gpl_path = true;
        } else if (prune_dead_exports_enabled()) {
            // First pruned start on an existing store: seed FS prewarm / preload set from gpl_used.bin so cold pruned
            // PR libraries defer cleanly instead of compiling hundreds of unused PSOs synchronously at boot.
            f.clear();
            read_manifest(store->dir() + "/gpl_used.bin");
        }
        ComputeManifestHeader hdr{};
        const bool valid = f.size() >= sizeof hdr &&
                           (std::memcpy(&hdr, f.data(), sizeof hdr),
                            std::memcmp(hdr.magic, kGplManifestMagic, 8) == 0 && hdr.version == kGplManifestVersion);
        if (valid) {
            const size_t n = (f.size() - sizeof hdr) / sizeof(GplManifestRecord);
            for (size_t i = 0; i < n; ++i) {
                GplManifestRecord rec{};
                std::memcpy(&rec, f.data() + sizeof hdr + i * sizeof(GplManifestRecord), sizeof rec);
                const StoreKey k{rec.key_lo, rec.key_hi};
                // When seeding from generic gpl_used.bin under pruning, only prewarm FS records (PR keys differ).
                if (!loaded_from_gpl_path && rec.kind == 0)
                    continue;
                if ((rec.kind == 0 || rec.kind == 1) && gpl.gpl_manifest_keys.insert(k).second) {
                    PrewarmItem it{rec.kind, rec};
                    it.akey = prewarm_library_alias_key(gpl, rec, dev->ctx->vrs(), &it.stages_known);
                    // A used FS with a Vulkan stage and no console pixel program is the depth-only QSM helper.
                    it.descriptor_free = rec.kind == 1 && rec.f0 && it.stages_known && !gpl.gpl_library_stages.at(k)[0];
                    if (store->contains_alias(it.akey)) {
                        gpl.gpl_preload_keys.insert(k);
                        to_warm.push_back(it);
                    }
                }
            }
            if (loaded_from_gpl_path) {
                std::error_code cut;
                if ((f.size() - sizeof hdr) % sizeof(GplManifestRecord)) // a torn tail: cut it off
                    std::filesystem::resize_file(gpl_path, sizeof hdr + n * sizeof(GplManifestRecord), cut);
                gpl.gpl_manifest_fd = cut ? os::kNoFd : os::open_append(gpl_path, false);
            } else {
                gpl.gpl_manifest_fd = os::open_append(gpl_path, true);
                ComputeManifestHeader nh{};
                std::memcpy(nh.magic, kGplManifestMagic, 8);
                nh.version = kGplManifestVersion;
                if (gpl.gpl_manifest_fd != os::kNoFd && !os::write_all(gpl.gpl_manifest_fd, &nh, sizeof nh)) {
                    os::close(gpl.gpl_manifest_fd);
                    gpl.gpl_manifest_fd = os::kNoFd;
                }
                gpl.gpl_manifest_keys.clear();
            }
        } else {
            gpl.gpl_manifest_fd = os::open_append(gpl_path, true);
            ComputeManifestHeader nh{};
            std::memcpy(nh.magic, kGplManifestMagic, 8);
            nh.version = kGplManifestVersion;
            if (gpl.gpl_manifest_fd != os::kNoFd && !os::write_all(gpl.gpl_manifest_fd, &nh, sizeof nh)) {
                os::close(gpl.gpl_manifest_fd);
                gpl.gpl_manifest_fd = os::kNoFd;
            }
        }
    }
    std::vector<GplPostBootPsoRecord> post_boot_psos;
    {
        const std::string pso_path = store->dir() + "/gpl_post_boot_psos.bin";
        std::lock_guard<std::mutex> plk(gpl.post_boot_pso_mu);
        std::vector<uint8_t> f;
        if (FILE* fp = std::fopen(pso_path.c_str(), "rb")) {
            std::fseek(fp, 0, SEEK_END);
            f.resize(size_t(std::max(0L, std::ftell(fp))));
            std::fseek(fp, 0, SEEK_SET);
            if (std::fread(f.data(), 1, f.size(), fp) != f.size())
                f.clear();
            std::fclose(fp);
        }
        ComputeManifestHeader hdr{};
        const bool valid = f.size() >= sizeof hdr && (std::memcpy(&hdr, f.data(), sizeof hdr),
                                                      std::memcmp(hdr.magic, kGplPostBootPsoMagic, 8) == 0 &&
                                                          hdr.version == kGplPostBootPsoVersion);
        if (valid) {
            const size_t n = (f.size() - sizeof hdr) / sizeof(GplPostBootPsoRecord);
            for (size_t i = 0; i < n; ++i) {
                GplPostBootPsoRecord rec{};
                std::memcpy(&rec, f.data() + sizeof hdr + i * sizeof(GplPostBootPsoRecord), sizeof rec);
                if (rec.desc_hash != 0 &&
                    gpl.post_boot_pso_keys.insert(StoreKey{rec.desc_hash, uint64_t(rec.root_key)}).second)
                    post_boot_psos.push_back(rec);
            }
            std::error_code cut;
            if ((f.size() - sizeof hdr) % sizeof(GplPostBootPsoRecord))
                std::filesystem::resize_file(pso_path, sizeof hdr + n * sizeof(GplPostBootPsoRecord), cut);
            gpl.post_boot_pso_fd = cut ? os::kNoFd : os::open_append(pso_path, false);
        } else {
            gpl.post_boot_pso_fd = os::open_append(pso_path, true);
            ComputeManifestHeader nh{};
            std::memcpy(nh.magic, kGplPostBootPsoMagic, 8);
            nh.version = kGplPostBootPsoVersion;
            if (gpl.post_boot_pso_fd != os::kNoFd && !os::write_all(gpl.post_boot_pso_fd, &nh, sizeof nh)) {
                os::close(gpl.post_boot_pso_fd);
                gpl.post_boot_pso_fd = os::kNoFd;
            }
        }
    }
    // Profiling layers may always return COMPILE_REQUIRED for binary restores. Leave
    // cache recording and live linking intact; skip only the speculative jobs.
    if (dev->ctx->config().perf.profile_lazy)
        return;
    if (to_warm.empty() && post_boot_psos.empty())
        return;
    for (const PrewarmItem& item : to_warm) {
        const StoreKey key{item.rec.key_lo, item.rec.key_hi};
        const PipelineJobKind kind = item.kind == 2   ? PipelineJobKind::PrewarmCompute
                                     : item.kind == 0 ? PipelineJobKind::PrewarmPr
                                                      : PipelineJobKind::PrewarmFs;
        const PipelineJobKey jkey{key.lo, key.hi, kind};
        gpl.scheduler.submit(
            jkey, PipelineJobPriority::Prewarm,
            [dev, &gpl, store, item]() -> PipelineJobOutcome {
                if (gpl.stop_prewarm.load(std::memory_order_acquire))
                    return PipelineJobOutcome::Done;
                const StoreKey key{item.rec.key_lo, item.rec.key_hi};
                const StoreKey akey = item.kind == 2
                                          ? prewarm_compute_alias_key(key, store_active_epoch_version(runtime_config()))
                                          : item.akey;
                if (item.kind == 2) {
                    if (__builtin_expect((pass_over_query_active() && key.lo == 0) || is_program_passed_over(key.lo) ||
                                             is_program_passed_over(key.lo ^ kStoreKindComputeBatchedLoTag),
                                         0))
                        return PipelineJobOutcome::Done;
                    {
                        std::lock_guard<std::mutex> lk(gpl.prewarm_mu);
                        if (gpl.prewarm_claimed.find(key) != gpl.prewarm_claimed.end() ||
                            gpl.prewarmed.find(key) != gpl.prewarmed.end() || !gpl.prewarm_in_flight.insert(key).second)
                            return PipelineJobOutcome::Done;
                    }
                    std::vector<uint8_t> sc_bytes;
                    std::vector<PipelineBinaryBlob> blobs;
                    ComputeSidecar sc;
                    VkPipeline pipe = VK_NULL_HANDLE;
                    uint64_t rbytes = 0;
                    if (store->lookup_alias(akey, sc_bytes, blobs)) {
                        std::string why;
                        bool skipped_pass_over = false;
                        if (!decode_compute_sidecar(sc_bytes, sc)) {
                            why = "sidecar decode failed";
                        } else if (__builtin_expect(pass_over_query_active() && !sc.pgo_facts.empty(), 0)) {
                            skipped_pass_over = true;
                        } else if (!reinstall_literal_samplers(dev, sc.samplers)) {
                            why = "literal sampler index mismatch";
                        } else {
                            ComputeBinaryRestoreDesc rdesc{sc.full_subgroups, sc.required_subgroup_size,
                                                           &sc.specialisation};
                            rdesc.native_v1 = sc.native_abi;
                            pipe = dev->ctx->restore_heap_compute_pipeline(rdesc, blobs, why);
                            if (pipe)
                                rbytes = estimate_binary_bytes(blobs);
                        }
                        if (!pipe && !skipped_pass_over) {
                            char kb[48];
                            std::snprintf(kb, sizeof kb, "key 0x%016llx", static_cast<unsigned long long>(key.lo));
                            record_restore_failure(dev, "CS prewarm", kb, why);
                        }
                    }
                    {
                        std::lock_guard<std::mutex> lk(gpl.prewarm_mu);
                        gpl.prewarm_in_flight.erase(key);
                        if (pipe) {
                            if (gpl.stop_prewarm.load(std::memory_order_acquire)) {
                                vkDestroyPipeline(dev->ctx->device(), pipe, nullptr);
                            } else {
                                GplCache::PrewarmedCompute pw{};
                                pw.pipeline = pipe;
                                std::copy(sc.console_group, sc.console_group + 3, pw.console_group);
                                pw.root_key = sc.root_key;
                                pw.launch = sc.launch;
                                pw.native_abi = sc.native_abi;
                                pw.reads_thread_counts = sc.reads_thread_counts;
                                pw.has_global_store = sc.has_global_store;
                                pw.all_addresses_from_descriptors = sc.all_addresses_from_descriptors;
                                pw.wave_groups = sc.wave_groups;
                                pw.program_id = sc.program_id;
                                pw.resident_bytes = rbytes;
                                pw.declared_buffer_slots = std::move(sc.declared_buffer_slots);
                                pw.pgo_recipe = std::move(sc.pgo_recipe);
                                pw.pgo_known = sc.has_pgo_section;
                                pw.rt_use = sc.rt_use;
                                pw.image_use = sc.image_use;
                                pw.sw_bvh_fallback = sc.sw_bvh_fallback;
                                gpl.prewarmed.emplace(key, std::move(pw));
                                ++gpl.binary_hits;
                                ++gpl.compute_manifest_prewarmed;
                            }
                        }
                    }
                    gpl.prewarm_cv.notify_all();
                } else if (item.kind == 0) {
                    {
                        std::lock_guard<std::mutex> lk(gpl.prewarm_mu);
                        if (gpl.prewarm_pr_claimed.find(key) != gpl.prewarm_pr_claimed.end() ||
                            gpl.prewarmed_pr.find(key) != gpl.prewarmed_pr.end() ||
                            !gpl.prewarm_pr_in_flight.insert(key).second)
                            return PipelineJobOutcome::Done;
                    }
                    std::vector<uint8_t> sc_bytes;
                    std::vector<PipelineBinaryBlob> blobs;
                    PrSidecar sc;
                    VkPipeline lib = VK_NULL_HANDLE;
                    if (store->lookup_alias(akey, sc_bytes, blobs)) {
                        std::string why;
                        bool skipped_pass_over = false;
                        if (!decode_pr_sidecar(sc_bytes, sc)) {
                            why = "sidecar decode failed";
                        } else if (__builtin_expect(pass_over_query_active(), 0) && [&] {
                                       if (sc.stages.empty())
                                           return true;
                                       for (const auto& st : sc.stages)
                                           if (st.program_hash == 0 || is_program_passed_over(st.program_hash))
                                               return true;
                                       return false;
                                   }()) {
                            skipped_pass_over = true;
                        } else if (!item.stages_known &&
                                   std::any_of(sc.stages.begin(), sc.stages.end(), [](const auto& st) {
                                       return st.program_hash != 0 &&
                                              library_has_scoped_override(LibraryStages{st.program_hash});
                                   })) {
                            // Used before gpl_used_stages.bin named its stages: the console key led to the stock
                            // binary an override replaces. Its next bind records its stages for the next start.
                            skipped_pass_over = true;
                        } else if (!reinstall_literal_samplers(dev, sc.samplers)) {
                            why = "literal sampler index mismatch";
                        } else {
                            GplPreRasterDesc rprd{};
                            rprd.polygon_mode = static_cast<VkPolygonMode>(item.rec.f0);
                            rprd.depth_clamp_enable = item.rec.f1 != 0;
                            rprd.conservative_raster = item.rec.f2;
                            rprd.patch_control_points = item.rec.f3;
                            rprd.stage_count = uint32_t(sc.stages.size());
                            for (uint32_t s = 0; s < rprd.stage_count; ++s) {
                                rprd.stages[s] = {sc.stages[s].stage, nullptr, &sc.stages[s].specialisation,
                                                  sc.stages[s].full_subgroups, sc.stages[s].required_subgroup_size};
                                // As the on-demand restore: a native-v1 stage maps set 3 (native_binding_abi.h).
                                rprd.stages[s].native_v1 = sc.stages[s].native_v1;
                            }
                            lib = dev->ctx->restore_gpl_pre_raster(rprd, blobs, why);
                        }
                        if (!lib && !skipped_pass_over) {
                            char kb[48];
                            std::snprintf(kb, sizeof kb, "key 0x%016llx", static_cast<unsigned long long>(key.lo));
                            record_restore_failure(dev, "GPL PR prewarm", kb, why);
                        }
                    }
                    {
                        std::lock_guard<std::mutex> lk(gpl.prewarm_mu);
                        gpl.prewarm_pr_in_flight.erase(key);
                        if (lib) {
                            if (gpl.stop_prewarm.load(std::memory_order_acquire)) {
                                vkDestroyPipeline(dev->ctx->device(), lib, nullptr);
                            } else {
                                GplCache::PrewarmedPr pw{};
                                pw.lib = lib;
                                pw.root_key = sc.root_key;
                                pw.vs_inputs = std::move(sc.vs_inputs);
                                pw.program_ids.reserve(sc.stages.size());
                                for (const auto& st : sc.stages)
                                    pw.program_ids.emplace_back(st.program_id, st.program_hash);
                                pw.declared_buffer_slots = std::move(sc.declared_buffer_slots);
                                pw.pgo_recipe = std::move(sc.pgo_recipe);
                                pw.rt_use = sc.rt_use;
                                pw.sw_bvh_fallback = sc.sw_bvh_fallback;
                                pw.all_addresses_from_descriptors = sc.all_addresses_from_descriptors;
                                pw.alias_key = akey;
                                gpl.prewarmed_pr.emplace(key, std::move(pw));
                                ++gpl.binary_hits;
                                ++gpl.gpl_manifest_prewarmed;
                            }
                        }
                    }
                    gpl.prewarm_cv.notify_all();
                } else if (item.kind == 1) {
                    if (item.rec.f0 != 0 && !item.descriptor_free &&
                        __builtin_expect((pass_over_query_active() && key.lo == 0) || is_program_passed_over(key.lo),
                                         0))
                        return PipelineJobOutcome::Done;
                    {
                        std::lock_guard<std::mutex> lk(gpl.prewarm_mu);
                        if (gpl.prewarm_fs_claimed.find(key) != gpl.prewarm_fs_claimed.end() ||
                            gpl.prewarmed_fs.find(key) != gpl.prewarmed_fs.end() ||
                            !gpl.prewarm_fs_in_flight.insert(key).second)
                            return PipelineJobOutcome::Done;
                    }
                    std::vector<uint8_t> sc_bytes;
                    std::vector<PipelineBinaryBlob> blobs;
                    FsSidecar sc;
                    VkPipeline lib = VK_NULL_HANDLE;
                    if (store->lookup_alias(akey, sc_bytes, blobs)) {
                        std::string why;
                        bool skipped_pass_over = false;
                        if (!decode_fs_sidecar(sc_bytes, sc)) {
                            why = "sidecar decode failed";
                        } else if (__builtin_expect(pass_over_query_active() && !sc.pgo_facts.empty(), 0)) {
                            skipped_pass_over = true;
                        } else if (!reinstall_literal_samplers(dev, sc.samplers)) {
                            why = "literal sampler index mismatch";
                        } else {
                            GplFragmentShaderDesc fsd{};
                            fsd.has_stage = item.rec.f0 != 0;
                            fsd.descriptor_free = item.descriptor_free;
                            fsd.samples = static_cast<VkSampleCountFlagBits>(item.rec.f1);
                            fsd.sample_shading = item.rec.f2 != 0;
                            std::memcpy(&fsd.min_sample_shading, &item.rec.f3, sizeof(float));
                            fsd.stage = {VK_SHADER_STAGE_FRAGMENT_BIT, nullptr, &sc.specialisation, false, 0};
                            fsd.stage.native_v1 = sc.native_abi;
                            lib = dev->ctx->restore_gpl_fragment_shader(fsd, blobs, why);
                        }
                        if (!lib && !skipped_pass_over) {
                            char kb[48];
                            std::snprintf(kb, sizeof kb, "key 0x%016llx", static_cast<unsigned long long>(key.lo));
                            record_restore_failure(dev, "GPL FS prewarm", kb, why);
                        }
                    }
                    {
                        std::lock_guard<std::mutex> lk(gpl.prewarm_mu);
                        gpl.prewarm_fs_in_flight.erase(key);
                        if (lib) {
                            if (gpl.stop_prewarm.load(std::memory_order_acquire)) {
                                vkDestroyPipeline(dev->ctx->device(), lib, nullptr);
                            } else {
                                gpl.prewarmed_fs.emplace(
                                    key, GplCache::PrewarmedFs{lib, sc.program_id, std::move(sc.declared_buffer_slots),
                                                               std::move(sc.pgo_recipe), sc.has_pgo_section, sc.rt_use,
                                                               sc.sw_bvh_fallback, sc.all_addresses_from_descriptors,
                                                               sc.input_words, sc.has_input_words, akey,
                                                               item.descriptor_free});
                                ++gpl.binary_hits;
                                ++gpl.gpl_manifest_prewarmed;
                            }
                        }
                    }
                    gpl.prewarm_cv.notify_all();
                }
                return PipelineJobOutcome::Done;
            },
            key.lo);
    }
    if (!post_boot_psos.empty() && dev->ctx->supports_gpl() && !runtime_config().pipeline_capture_path.empty()) {
        auto cap = std::make_shared<PipelineCapture>();
        std::string cap_why;
        if (read_pipeline_capture(runtime_config().pipeline_capture_path, runtime_config().pipeline_capture_tag, *cap,
                                  cap_why) &&
            !cap->pipelines.empty()) {
            auto has_nonzero_abi_padding = [](const GraphicsPipelineDesc& d) noexcept -> bool {
                for (const auto& rt : d.d3d_blend.render_target)
                    if (rt.pad[0] || rt.pad[1] || rt.pad[2])
                        return true;
                return d.d3d_depth_stencil.pad[0] || d.d3d_depth_stencil.pad[1];
            };
            std::unordered_map<uint64_t, size_t> by_hash;
            by_hash.reserve(cap->pipelines.size());
            for (size_t i = 0; i < cap->pipelines.size(); ++i) {
                const CapturedPipeline& c = cap->pipelines[i];
                by_hash.emplace(c.desc_hash, i);
                if (has_nonzero_abi_padding(c.desc)) {
                    GraphicsPipelineDesc norm = c.desc;
                    for (int s = 0; s < 7; ++s) {
                        if (c.program_size[s])
                            *stage_refs(norm, s) = {nullptr, c.program_size[s], c.program_hash[s]};
                    }
                    norm.uses_mesh_pipeline = norm.ms.present();
                    map_graphics_pipeline_desc(norm, 0);
                    const uint64_t norm_hash = hash_graphics_pipeline_desc(norm);
                    if (norm_hash != c.desc_hash)
                        by_hash.emplace(norm_hash, i);
                }
            }
            const bool vrs = dev->ctx->vrs();
            struct PendingPostBootLink {
                uint64_t desc_hash = 0;
                uint32_t root_key = 0;
                size_t pipe_idx = 0;
            };
            std::vector<PendingPostBootLink> pending_links;
            pending_links.reserve(post_boot_psos.size());
            // Pass 1: finish populating `gpl_preload_keys` completely before submitting any worker link job, because
            // workers read `gpl_preload_keys` without taking `gpl_manifest_mu` (S11).
            for (const GplPostBootPsoRecord& rec : post_boot_psos) {
                const auto it = by_hash.find(rec.desc_hash);
                if (it == by_hash.end())
                    continue;
                const size_t pipe_idx = it->second;
                const CapturedPipeline& c = cap->pipelines[pipe_idx];
                GraphicsPipelineDesc d = c.desc;
                bool stages_ok = true;
                for (int s = 0; s < 7; ++s) {
                    if (!c.program_size[s])
                        continue;
                    const auto pit = cap->programs.find(c.program_hash[s]);
                    if (pit == cap->programs.end() || pit->second.size() != c.program_size[s]) {
                        stages_ok = false;
                        break;
                    }
                    *stage_refs(d, s) = {pit->second.data(), c.program_size[s], c.program_hash[s]};
                }
                if (!stages_ok)
                    continue;
                d.uses_mesh_pipeline = d.ms.present();
                map_graphics_pipeline_desc(d, 0);
                const uint64_t norm_hash = hash_graphics_pipeline_desc(d);
                if (norm_hash != c.desc_hash && hash_graphics_pipeline_desc_legacy(d) != c.desc_hash)
                    continue;
                normalize_graphics_pipeline_padding(d);
                const GplCache::FsKey fsk = make_fs_key(d);
                const StoreKey fs_skey = fsk.has_ps ? store_key_fs(fsk) : StoreKey{};
                const bool fs_warm = !fsk.has_ps || store->contains_alias(fs_aliases(fsk, vrs).active);
                if (!fs_warm)
                    continue;
                const GplCache::PrKey generic_prk = make_pr_key(d);
                const StoreKey generic_pr_skey = store_key_pr(generic_prk);
                GplCache::PrKey prk = generic_prk;
                if (prune_dead_exports_enabled())
                    link_live_outputs(dev, d, prk, /*allow_translate=*/false);
                const StoreKey pr_skey = store_key_pr(prk);
                const bool pr_warm = store->contains_alias(pr_aliases(prk, vrs).active) ||
                                     (prk.prune_outputs && store->contains_alias(pr_aliases(generic_prk, vrs).active));
                if (!pr_warm)
                    continue;
                {
                    std::lock_guard<std::mutex> glk(gpl.gpl_manifest_mu);
                    gpl.gpl_preload_keys.insert(pr_skey);
                    if (prk.prune_outputs)
                        gpl.gpl_preload_keys.insert(generic_pr_skey);
                    if (fsk.has_ps)
                        gpl.gpl_preload_keys.insert(fs_skey);
                }
                pending_links.push_back({rec.desc_hash, rec.root_key, pipe_idx});
            }
            // Pass 2: submit GfxLink jobs now that `gpl_preload_keys` is immutable for workers.
            for (const PendingPostBootLink& link : pending_links) {
                const PipelineJobKey lkey{link.desc_hash, uint64_t(link.root_key), PipelineJobKind::GfxLink};
                gpl.scheduler.submit(
                    lkey, PipelineJobPriority::Prewarm,
                    [dev, &gpl, cap, pipe_idx = link.pipe_idx, root_key = link.root_key,
                     desc_hash = link.desc_hash]() -> PipelineJobOutcome {
                        if (gpl.stop_prewarm.load(std::memory_order_acquire))
                            return PipelineJobOutcome::Done;
                        const CapturedPipeline& cp = cap->pipelines[pipe_idx];
                        GraphicsPipelineDesc desc = cp.desc;
                        for (int s = 0; s < 7; ++s) {
                            if (!cp.program_size[s])
                                continue;
                            const auto pit = cap->programs.find(cp.program_hash[s]);
                            if (pit == cap->programs.end() || pit->second.size() != cp.program_size[s])
                                return PipelineJobOutcome::Done;
                            *stage_refs(desc, s) = {pit->second.data(), cp.program_size[s], cp.program_hash[s]};
                        }
                        desc.uses_mesh_pipeline = desc.ms.present();
                        map_graphics_pipeline_desc(desc, 0);
                        normalize_graphics_pipeline_padding(desc);
                        XsRootSignature rs{};
                        rs.entry = std::make_shared<RootEntry>();
                        rs.entry->key = root_key;
                        desc.raw_root_signature = &rs;
                        auto entry = build_graphics(dev, desc, /*rip=*/0, /*record=*/false);
                        if (entry && entry->gfx_deferred && !entry->ready.load(std::memory_order_acquire))
                            materialize_graphics(dev, *entry);
                        if (entry && !entry->pipeline && !entry->refusal.empty())
                            gpl.scheduler.record_failure(PipelineJobKind::GfxLink, desc_hash, entry->identity,
                                                         entry->refusal);
                        return PipelineJobOutcome::Done;
                    },
                    link.desc_hash, "prewarm_post_boot_gfx_pso");
            }
        }
    }
}
void stop_compute_prewarm(XsDevice* dev) {
    if (!dev || !dev->gpl_cache)
        return;
    GplCache& gpl = *dev->gpl_cache;
    gpl.stop_prewarm.store(true, std::memory_order_release);
    pgo_stop_workers(dev);
    gpl.scheduler.stop();
    {
        std::lock_guard<std::mutex> lk(gpl.prewarm_mu);
        for (auto& [k, pw] : gpl.prewarmed)
            if (pw.pipeline)
                vkDestroyPipeline(dev->ctx->device(), pw.pipeline, nullptr);
        gpl.prewarmed.clear();
        gpl.prewarm_in_flight.clear();
        gpl.prewarm_claimed.clear();
        for (auto& [k, pw] : gpl.prewarmed_pr)
            if (pw.lib)
                vkDestroyPipeline(dev->ctx->device(), pw.lib, nullptr);
        gpl.prewarmed_pr.clear();
        gpl.prewarm_pr_in_flight.clear();
        gpl.prewarm_pr_claimed.clear();
        for (auto& [k, pw] : gpl.prewarmed_fs)
            if (pw.lib)
                vkDestroyPipeline(dev->ctx->device(), pw.lib, nullptr);
        gpl.prewarmed_fs.clear();
        gpl.prewarm_fs_in_flight.clear();
        gpl.prewarm_fs_claimed.clear();
    }
    {
        std::lock_guard<std::mutex> mlk(gpl.manifest_mu);
        if (gpl.manifest_fd != os::kNoFd) {
            os::close(gpl.manifest_fd);
            gpl.manifest_fd = os::kNoFd;
        }
        gpl.manifest_keys.clear();
        gpl.compute_manifest_seeded = false;
    }
    {
        std::lock_guard<std::mutex> glk(gpl.gpl_manifest_mu);
        if (gpl.gpl_manifest_fd != os::kNoFd) {
            os::close(gpl.gpl_manifest_fd);
            gpl.gpl_manifest_fd = os::kNoFd;
        }
        gpl.gpl_manifest_keys.clear();
        gpl.gpl_preload_keys.clear();
        if (gpl.gpl_stages_fd != os::kNoFd) {
            os::close(gpl.gpl_stages_fd);
            gpl.gpl_stages_fd = os::kNoFd;
        }
        gpl.gpl_library_stages.clear();
    }
    {
        std::lock_guard<std::mutex> plk(gpl.post_boot_pso_mu);
        if (gpl.post_boot_pso_fd != os::kNoFd) {
            os::close(gpl.post_boot_pso_fd);
            gpl.post_boot_pso_fd = os::kNoFd;
        }
        gpl.post_boot_pso_keys.clear();
    }
}
void destroy_gpl_cache(XsDevice* dev) {
    if (!dev)
        return;
    if (!dev->gpl_cache) {
        if (dev->ctx) {
            const VkDevice d = dev->ctx->device();
            for (auto& [h, e] : dev->psos) {
                if (VkPipeline qp = e->quad_sample_mask_pipeline.exchange(VK_NULL_HANDLE, std::memory_order_acq_rel))
                    vkDestroyPipeline(d, qp, nullptr);
                if (VkPipeline mp = e->batched_ms_pipeline.exchange(VK_NULL_HANDLE, std::memory_order_acq_rel))
                    vkDestroyPipeline(d, mp, nullptr);
            }
        }
        return;
    }
    stop_compute_prewarm(dev);
    pgo_destroy_state(dev);
    if (dev->ctx) {
        const VkDevice d = dev->ctx->device();
        for (auto& [h, e] : dev->psos) {
            if (VkPipeline qp = e->quad_sample_mask_pipeline.exchange(VK_NULL_HANDLE, std::memory_order_acq_rel))
                vkDestroyPipeline(d, qp, nullptr);
            if (VkPipeline bp = e->batched_cs_pipeline.exchange(VK_NULL_HANDLE, std::memory_order_acq_rel)) {
                if (!e->batched_cs_family_owned.load(std::memory_order_acquire))
                    vkDestroyPipeline(d, bp, nullptr);
            }
            if (VkPipeline mp = e->batched_ms_pipeline.exchange(VK_NULL_HANDLE, std::memory_order_acq_rel))
                vkDestroyPipeline(d, mp, nullptr);
        }
    }
    const VkDevice d = dev->ctx->device();
    {
        std::lock_guard<std::mutex> lk(dev->gpl_cache->family_batched_mu);
        for (auto& [fid, fp] : dev->gpl_cache->family_batched_pipelines) {
            if (fp != VK_NULL_HANDLE)
                vkDestroyPipeline(d, fp, nullptr);
        }
        dev->gpl_cache->family_batched_pipelines.clear();
    }
    dev->gpl_cache->vi.destroy_all(d);
    dev->gpl_cache->pr.destroy_all(d);
    dev->gpl_cache->fs.destroy_all(d);
    dev->gpl_cache->fo.destroy_all(d);
    delete dev->gpl_cache;
    dev->gpl_cache = nullptr;
}
void gpl_end_frame(XsDevice* dev) noexcept {
    if (!dev || !dev->gpl_cache)
        return;
    GplCache& g = *dev->gpl_cache;
    maybe_switch_scheduler_to_play_on_present(dev);
    const uint32_t r = g.frame_restores.exchange(0, std::memory_order_relaxed);
    const uint64_t us = g.frame_restore_us.exchange(0, std::memory_order_relaxed);
    uint32_t wr = g.worst_frame_restores.load(std::memory_order_relaxed);
    while (r > wr && !g.worst_frame_restores.compare_exchange_weak(wr, r, std::memory_order_relaxed)) {
    }
    uint64_t wus = g.worst_frame_restore_us.load(std::memory_order_relaxed);
    while (us > wus && !g.worst_frame_restore_us.compare_exchange_weak(wus, us, std::memory_order_relaxed)) {
    }
}
GplStats device_gpl_stats(void* com_device) noexcept {
    const auto* dev = static_cast<const XsDevice*>(com_device);
    if (!dev || !dev->gpl_cache)
        return {};
    const GplCache& g = *dev->gpl_cache;
    return {
        g.vi_built.load(std::memory_order_relaxed),
        g.pr_built.load(std::memory_order_relaxed),
        g.fs_built.load(std::memory_order_relaxed),
        g.fo_built.load(std::memory_order_relaxed),
        g.fast_links.load(std::memory_order_relaxed),
        g.binary_hits.load(std::memory_order_relaxed),
        g.binary_misses.load(std::memory_order_relaxed),
        g.binary_restore_failures.load(std::memory_order_relaxed),
        dev->ctx ? dev->ctx->binary_nvdict_transcoded() : 0u,
        dev->ctx ? dev->ctx->binary_nvdict_unhandled() : 0u,
        g.compute_deferred.load(std::memory_order_relaxed),
        g.compute_resident.load(std::memory_order_relaxed),
        g.compute_resident_bytes.load(std::memory_order_relaxed),
        g.compute_manifest_prewarmed.load(std::memory_order_relaxed),
        g.gpl_manifest_prewarmed.load(std::memory_order_relaxed),
        g.pr_bound.load(std::memory_order_relaxed),
        g.fs_bound.load(std::memory_order_relaxed),
        g.compute_bound.load(std::memory_order_relaxed),
        g.gfx_deferred.load(std::memory_order_relaxed),
        std::max(g.worst_frame_restores.load(std::memory_order_relaxed),
                 g.frame_restores.load(std::memory_order_relaxed)),
        std::max(g.worst_frame_restore_us.load(std::memory_order_relaxed),
                 g.frame_restore_us.load(std::memory_order_relaxed)),
        g.total_restore_us.load(std::memory_order_relaxed),
        g.lazy_store_misses.load(std::memory_order_relaxed),
        g.compute_prepare_enqueued.load(std::memory_order_relaxed),
    };
}

} // namespace host::gfx
