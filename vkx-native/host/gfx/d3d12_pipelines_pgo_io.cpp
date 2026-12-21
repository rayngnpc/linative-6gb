#include "diag/diag.h"
#include "gfx/d3d12_pipelines_pgo_internal.h"
#include "os/lock.h"
#include "os/thread.h"

namespace host::gfx {

namespace pipeline_detail {

constexpr std::string_view kWitnessHeader = "# pgo-witnesses v1";
constexpr std::string_view kWitnessHeaderV2 = "# pgo-witnesses v2";

// Each fact column is the hex encoding of its existing little-endian sidecar vector, including its count.
// This keeps the translator, disk cache and witnesses on one field encoding with no struct padding.
std::string fact_column(const auto& facts, auto write) {
    SidecarWriter w;
    write(w, facts);
    constexpr char digits[] = "0123456789abcdef";
    std::string col;
    col.reserve(2 * w.size());
    for (size_t i = 0; i < w.size(); ++i) {
        col += digits[w.data()[i] >> 4];
        col += digits[w.data()[i] & 15];
    }
    return col;
}

bool parse_number(std::string_view s, auto& n, int base) {
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), n, base);
    return ec == std::errc{} && end == s.data() + s.size();
}

bool parse_column(std::string_view col, auto& facts, auto read) {
    if (col.size() % 2)
        return false;
    std::vector<uint8_t> bytes(col.size() / 2);
    for (size_t i = 0; i < bytes.size(); ++i)
        if (!parse_number(col.substr(i * 2, 2), bytes[i], 16))
            return false;
    SidecarReader r(bytes.data(), bytes.size());
    return read(r, facts) && r.eof();
}

bool read_witness_rows(std::istream& in, std::vector<PgoWitness>& rows, bool v2) {
    std::vector<PgoWitness> parsed;
    const size_t ncols = v2 ? 7u : 6u;
    for (std::string line; std::getline(in, line);) {
        if (line.empty() || line[0] == '#')
            continue;
        std::array<std::string_view, 7> cols{};
        std::string_view rest(line);
        for (size_t i = 0; i + 1 < ncols; ++i) {
            const size_t tab = rest.find('\t');
            if (tab == rest.npos)
                return false;
            cols[i] = rest.substr(0, tab);
            rest.remove_prefix(tab + 1);
        }
        cols[ncols - 1] = rest;
        PgoWitness row;
        if (cols[0] != "CS" && cols[0] != "FS")
            return false;
        row.compute = cols[0] == "CS";
        if (!parse_number(cols[1], row.stage_hash, 16) || !row.stage_hash ||
            !parse_number(cols[2], row.observations, 10) || !row.observations ||
            !parse_column(cols[3], row.facts.image_classes, read_image_class_facts) ||
            !parse_column(cols[4], row.facts.buffer_meta, read_buffer_meta_facts) ||
            !parse_column(cols[5], row.facts.image_meta, read_image_meta_facts) ||
            (v2 && !parse_column(cols[6], row.facts.user_data_consts, read_user_data_const_facts)) ||
            !canonicalize_pgo_facts(row.facts))
            return false;
        // Legacy descriptor-specialized variants baked mutable heap contents into SPIR-V.
        if (row.facts.image_classes.empty() && row.facts.buffer_meta.empty() && row.facts.image_meta.empty() &&
            !row.facts.user_data_consts.empty())
            parsed.push_back(std::move(row));
    }
    if (!in.eof() || in.bad())
        return false;
    rows.swap(parsed);
    return true;
}

auto witness_stage(const PgoWitness& w) {
    return std::pair(w.compute, w.stage_hash);
}
auto witness_key(const PgoWitness& w) {
    return std::tie(w.compute, w.stage_hash, w.facts.image_classes, w.facts.buffer_meta, w.facts.image_meta,
                    w.facts.user_data_consts);
}

void rank_witnesses(std::vector<PgoWitness>& rows) {
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return witness_key(a) < witness_key(b); });
    size_t kept = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        if (kept && witness_key(rows[kept - 1]) == witness_key(rows[i])) {
            auto& count = rows[kept - 1].observations;
            count += std::min(UINT64_MAX - count, rows[i].observations);
        } else {
            if (i != kept)
                rows[kept] = std::move(rows[i]);
            ++kept;
        }
    }
    rows.resize(kept);
    // Stable ties keep their canonical fact order, independently of lookup or merge order.
    std::stable_sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
        if (witness_stage(a) != witness_stage(b))
            return witness_stage(a) < witness_stage(b);
        return a.observations > b.observations;
    });
    std::pair<bool, uint64_t> stage{};
    size_t n = 0;
    std::erase_if(rows, [&](const auto& row) {
        if (stage != witness_stage(row)) {
            stage = witness_stage(row);
            n = 0;
        }
        return ++n > GplCache::PgoState::kMaxVariantsPerStage;
    });
}

bool merge_witness_file(const std::string& path, std::vector<PgoWitness> rows) {
    std::error_code ec;
    if (auto parent = std::filesystem::path(path).parent_path(); !parent.empty()) {
        std::filesystem::create_directories(parent, ec);
        if (ec)
            return false;
    }
    // Serialize read/modify/rename even when different game states collect into the same file.
    bool existed = false;
    int err = 0;
    const os::Fd lock =
        os::open_file(path + ".lock", os::OpenMode::read_write, os::OpenDisp::open_always, existed, err);
    if (lock == os::kNoFd)
        return false;
    struct Close {
        os::Fd fd;
        ~Close() { os::close(fd); }
    } close_lock{lock};
    if (os::lock_file(lock, os::LockKind::exclusive, true) != os::LockResult::held)
        return false;
    if (std::filesystem::exists(path, ec)) {
        std::vector<PgoWitness> prior;
        if (!read_pgo_witnesses(path, prior))
            return false;
        rows.insert(rows.end(), std::make_move_iterator(prior.begin()), std::make_move_iterator(prior.end()));
    } else if (ec)
        return false;
    rank_witnesses(rows);
    // Unique to this process and thread; the lock above keeps writers of this path apart.
    const std::string tmp = path + ".tmp." + std::to_string(os::process_id()) + "." + std::to_string(os::thread_id());
    FILE* f = std::fopen(tmp.c_str(), "w");
    if (!f)
        return false;
    bool ok = false;
    if (f) {
        const bool any_udc = std::any_of(rows.begin(), rows.end(),
                                         [](const PgoWitness& w) { return !w.facts.user_data_consts.empty(); });
        if (any_udc) {
            std::fprintf(f,
                         "%s\n# stage\thash\tobservations\timage_classes\tbuffer_meta\timage_meta\tuser_data_consts "
                         "(sidecar hex)\n",
                         kWitnessHeaderV2.data());
            for (const auto& w : rows)
                std::fprintf(f, "%s\t%016llx\t%llu\t%s\t%s\t%s\t%s\n", w.compute ? "CS" : "FS",
                             (unsigned long long)w.stage_hash, (unsigned long long)w.observations,
                             fact_column(w.facts.image_classes, write_image_class_facts).c_str(),
                             fact_column(w.facts.buffer_meta, write_buffer_meta_facts).c_str(),
                             fact_column(w.facts.image_meta, write_image_meta_facts).c_str(),
                             fact_column(w.facts.user_data_consts, write_user_data_const_facts).c_str());
        } else {
            std::fprintf(f, "%s\n# stage\thash\tobservations\timage_classes\tbuffer_meta\timage_meta (sidecar hex)\n",
                         kWitnessHeader.data());
            for (const auto& w : rows)
                std::fprintf(f, "%s\t%016llx\t%llu\t%s\t%s\t%s\n", w.compute ? "CS" : "FS",
                             (unsigned long long)w.stage_hash, (unsigned long long)w.observations,
                             fact_column(w.facts.image_classes, write_image_class_facts).c_str(),
                             fact_column(w.facts.buffer_meta, write_buffer_meta_facts).c_str(),
                             fact_column(w.facts.image_meta, write_image_meta_facts).c_str());
        }
        ok = !std::ferror(f);
        ok = std::fclose(f) == 0 && ok;
    }
    if (ok) {
        std::filesystem::rename(tmp, path, ec);
        if (!ec)
            return true;
    }
    std::filesystem::remove(tmp, ec);
    return false;
}

size_t pgo_load_profile_into(XsDevice* dev, GplCache::PgoState& pgo, const std::string& path) {
    std::ifstream tf(path);
    std::string line;
    if (!std::getline(tf, line) || !line.starts_with("# pgo-witnesses"))
        return 0;
    const bool is_v1 = (line == kWitnessHeader);
    const bool is_v2 = (line == kWitnessHeaderV2);
    std::vector<PgoWitness> rows;
    if ((!is_v1 && !is_v2) || !read_witness_rows(tf, rows, is_v2)) {
        char q[256];
        DIAG(gfx_pgo_witness_io, "op=read path=%s", diag::quote(q, sizeof q, path.c_str()));
        return 0;
    }
    rank_witnesses(rows);
    std::lock_guard lk(pgo.mu);
    size_t loaded = 0;
    for (auto& w : rows) {
        auto& dst = pgo.profile_facts[w.compute][w.stage_hash];
        if (dst.size() < GplCache::PgoState::kMaxVariantsPerStage &&
            std::find(dst.begin(), dst.end(), w.facts) == dst.end()) {
            dst.push_back(std::move(w.facts));
            ++loaded;
        }
    }
    if (loaded > 0) {
        pgo.profile_entries.fetch_add(loaded, std::memory_order_release);
        pgo_recompute_active_work_locked(pgo);
        pgo_refresh_all_entries_locked(dev, pgo);
    }
    return loaded;
}

} // namespace pipeline_detail

using namespace pipeline_detail;

namespace {
thread_local bool g_pgo_force_generic = false;
} // namespace

bool read_pgo_witnesses(const std::string& path, std::vector<PgoWitness>& rows) {
    std::ifstream in(path);
    std::string header;
    if (!std::getline(in, header))
        return false;
    const bool is_v1 = (header == kWitnessHeader);
    const bool is_v2 = (header == kWitnessHeaderV2);
    if ((!is_v1 && !is_v2) || !read_witness_rows(in, rows, is_v2))
        return false;
    rank_witnesses(rows);
    return true;
}

PgoPrebuildResult prebuild_pgo_variant(void* com_device, const PgoWitness& w, const ShaderProgramRef& program,
                                       const GraphicsPipelineDesc* graphics, std::string_view name) {
    auto* dev = static_cast<XsDevice*>(com_device);
    if (!dev || !program.present() || w.stage_hash != program.hash_fnv1a || w.facts.user_data_consts.empty() ||
        !w.facts.image_classes.empty() || !w.facts.buffer_meta.empty() || !w.facts.image_meta.empty())
        return PgoPrebuildResult::failed;
    if (dev->ctx->config().diag.shader_is_overridden(w.stage_hash))
        return PgoPrebuildResult::skipped_override;
    if (!dev->ctx->binary_store() ||
        (!w.compute && (!graphics || !dev->ctx->supports_gpl() || graphics->ps.hash_fnv1a != w.stage_hash ||
                        graphics->ps.size_bytes != program.size_bytes)))
        return PgoPrebuildResult::failed;
    const auto fsk = graphics ? pgo_fs_key(make_fs_key(*graphics), w.facts) : GplCache::FsKey{};
    const auto keys =
        w.compute
            ? compute_aliases(store_key_compute_with_facts(w.stage_hash, program.size_bytes, w.facts), w.stage_hash)
            : fs_aliases(fsk, dev->ctx->vrs());
    const auto& akey = keys.active;
    auto* store = dev->ctx->binary_store();
    auto mark_and_notify = [&] {
        StoreKey ckey{};
        if (store->alias_target(akey, ckey))
            pgo_mark_store_stage(store, w.compute, w.stage_hash, ckey);
        if (dev->gpl_cache) {
            if (auto* pgo = dev->gpl_cache->pgo.load(std::memory_order_acquire)) {
                std::lock_guard lk(pgo->mu);
                {
                    pgo->store_has_pgo.store(true, std::memory_order_release);
                    std::erase_if(pgo->variants, [](const auto& kv) {
                        return kv.second.status == GplCache::PgoState::VariantStatus::MissingInStore;
                    });
                    pgo_recompute_active_work_locked(*pgo);
                    pgo_refresh_all_entries_locked(dev, *pgo);
                }
            }
        }
    };
    if (keys.warm(*store)) {
        mark_and_notify();
        return PgoPrebuildResult::already_warm;
    }
    VkPipeline pipeline = VK_NULL_HANDLE;
    if (w.compute) {
        pipeline = pgo_build_specialized_compute(dev, program, name, w.facts, false);
    } else {
        GplCache::FsSlot slot;
        pgo_build_fragment_library(dev, program, name, w.facts, fsk, slot, false);
        pipeline = slot.lib;
    }
    if (pipeline)
        vkDestroyPipeline(dev->ctx->device(), pipeline, nullptr);
    if (!store->contains_alias(akey))
        return PgoPrebuildResult::failed;
    mark_and_notify();
    return PgoPrebuildResult::built;
}

bool pgo_specialize_enabled() noexcept {
    const int ov = g_pgo_override.load(std::memory_order_relaxed);
    return ov >= 0 ? (ov != 0) : runtime_config().vk.pgo.specialize;
}

void set_pgo_specialize_for_test(int state) noexcept {
    g_pgo_override.store(state < 0 ? -1 : (state != 0 ? 1 : 0), std::memory_order_release);
}

ScopedForceGenericPgo::ScopedForceGenericPgo() noexcept : prev(g_pgo_force_generic) {
    g_pgo_force_generic = true;
}

ScopedForceGenericPgo::~ScopedForceGenericPgo() noexcept {
    g_pgo_force_generic = prev;
}

bool pgo_force_generic_active() noexcept {
    return g_pgo_force_generic;
}

static bool pgo_matches_profile(const GplCache::PgoState& pgo, bool compute, uint64_t stage_hash,
                                const PgoSpecFacts& facts) {
    const auto& full = pgo.profile_facts[compute];
    auto it = full.find(stage_hash);
    return it != full.end() && std::find(it->second.begin(), it->second.end(), facts) != it->second.end();
}

static bool pgo_enqueue_variant_locked(GplCache::PgoState& pgo, const XsPipelineState* pso,
                                       const std::shared_ptr<GplCache::PgoState::PgoPsoRecord>& rec, uint32_t wid,
                                       const PgoSpecFacts& facts, bool limit_online) {
    const auto* store = pso->dev->ctx ? pso->dev->ctx->binary_store() : nullptr;
    bool warm = false;
    if (store && (rec->is_compute || rec->use_gpl)) {
        const StoreKey key =
            rec->is_compute
                ? compute_aliases(store_key_compute_with_facts(rec->stage_hash, rec->bytecode.size(), facts),
                                  rec->stage_hash)
                      .active
                : fs_aliases(pgo_fs_key(rec->base_fsk, facts), pso->dev->ctx->vrs()).active;
        warm = store->contains_alias(key);
    }
    if (!warm && (pgo.restore_only || (limit_online && pgo.pending_cold_jobs.load(std::memory_order_relaxed) >=
                                                           pgo.max_pending_online_jobs)))
        return false;
    GplCache::PgoState::Job job{};
    job.entry = pso->entry.get();
    job.rec = rec;
    job.witness_id = wid;
    job.facts = facts;
    return pgo_submit_scheduler_job(pso->dev, pgo, std::move(job), warm, /*count_cold=*/!warm);
}

template <bool LogStages>
static SpecializedPipelineResult lookup_pgo_variant(GplCache::PgoState& pgo, const XsPipelineState* pso, bool compute,
                                                    const RootBinder& binder) {
    SpecializedPipelineResult res{};
    pgo.lookups.fetch_add(1, std::memory_order_relaxed);
    // Per-lookup witness counts (GFX_PGO_WITNESS_OUT) and stage logging count every lookup: no repeats then.
    const bool repeatable = !LogStages && pgo.witness_out.empty();
    auto repeat_as = [&](PgoRepeat r) { res.repeat = repeatable ? r : PgoRepeat::None; };

    const uint64_t stage_hash = pso->entry->pgo_stage_hash.load(std::memory_order_relaxed);
    uint32_t live_cvals[kMaxRootArgumentDwords]{};
    const uint32_t live_cmask = binder.bound_constant_dwords(compute, live_cvals);
    if (!stage_hash || !live_cmask) {
        pgo.witness_missing.fetch_add(1, std::memory_order_relaxed);
        repeat_as(PgoRepeat::Missing);
        if constexpr (LogStages) {
            if (stage_hash) {
                std::lock_guard lk(pgo.mu);
                auto& stage = (*pgo.stage_stats)[stage_hash];
                stage.compute = compute;
                ++stage.missing;
            }
        }
        return res;
    }
    pgo.witness_complete.fetch_add(1, std::memory_order_relaxed);
    PgoSpecFacts witness_facts;

    SpecializedPipelineHolder* ready_holder = nullptr;
    bool handled_shared = false;
    if constexpr (!LogStages) {
        if (pgo.witness_out.empty()) {
            // Ready root-constant variants only need a shared lock when observations are disabled.
            std::shared_lock rlk(pgo.mu);
            const auto rit = pgo.psos.find(pso->entry.get());
            if (rit == pgo.psos.end() || !rit->second) {
                repeat_as(PgoRepeat::Complete);
                return res;
            }
            for (uint32_t wid : rit->second->ready_const_wids) {
                if (wid >= pgo.interner.table.size())
                    continue;
                const PgoSpecFacts& facts = pgo.interner.table[wid];
                if (facts.user_data_consts.empty() || !facts.image_classes.empty() || !facts.buffer_meta.empty() ||
                    !facts.image_meta.empty() ||
                    !user_data_consts_match_live(facts.user_data_consts, live_cmask, live_cvals))
                    continue;
                const auto vit = pgo.variants.find({pso->entry.get(), wid});
                if (vit == pgo.variants.end() || vit->second.status != GplCache::PgoState::VariantStatus::Ready ||
                    !vit->second.holder || !vit->second.holder->pipeline)
                    continue;
                vit->second.holder->retain();
                ready_holder = vit->second.holder;
                pgo.ready_hits.fetch_add(1, std::memory_order_relaxed);
                pgo.user_const_ready_hits.fetch_add(1, std::memory_order_relaxed);
                res.witnessed_const_mask = user_data_consts_mask(facts.user_data_consts);
                repeat_as(PgoRepeat::ReadyUserConst);
                handled_shared = true;
                break;
            }
        }
    }
    if (!handled_shared) {
        std::unique_lock lk(pgo.mu);
        repeat_as(PgoRepeat::Complete);
        auto rit = pgo.psos.find(pso->entry.get());
        if (rit == pgo.psos.end() || !rit->second)
            return res;
        const auto& rec = rit->second;
        GplCache::PgoState::StageStats* stage = nullptr;
        if constexpr (LogStages) {
            stage = &(*pgo.stage_stats)[stage_hash];
            stage->compute = compute;
            ++stage->complete;
        }

        bool had_ready_const_miss = false;
        {
            // Fast O(1) CPU witness check against any Ready user_data_consts variant for this PSO (<= 4 entries).
            // Handles both exact (`known_mask == ~0u`) and partial known-bits (`(live & known_mask) == known_value`)
            // specializations without GPU readback.
            if (!rec->ready_const_wids.empty()) {
                for (uint32_t rwid : rec->ready_const_wids) {
                    if (rwid >= pgo.interner.table.size())
                        continue;
                    const PgoSpecFacts& vf = pgo.interner.table[rwid];
                    if (vf.user_data_consts.empty() ||
                        (!vf.image_classes.empty() || !vf.buffer_meta.empty() || !vf.image_meta.empty()) ||
                        !user_data_consts_match_live(vf.user_data_consts, live_cmask, live_cvals))
                        continue;
                    auto vit = pgo.variants.find({pso->entry.get(), rwid});
                    if (vit != pgo.variants.end() && vit->second.status == GplCache::PgoState::VariantStatus::Ready &&
                        vit->second.holder && vit->second.holder->pipeline) {
                        vit->second.holder->retain();
                        ready_holder = vit->second.holder;
                        if (!pgo.witness_out.empty())
                            ++pgo.witness_counts[{compute, stage_hash, rwid}];
                        if constexpr (LogStages)
                            ++stage->ready;
                        pgo.ready_hits.fetch_add(1, std::memory_order_relaxed);
                        pgo.user_const_ready_hits.fetch_add(1, std::memory_order_relaxed);
                        res.witnessed_const_mask = user_data_consts_mask(vf.user_data_consts);
                        repeat_as(PgoRepeat::ReadyUserConst);
                        break;
                    }
                }
                if (!ready_holder)
                    had_ready_const_miss = true;
            }
            if (!ready_holder) {
                // Check profile entries first so partial known-bits profile facts match even if unmasked bits vary.
                bool matched_profile_const = false;
                if (auto pit = pgo.profile_facts[compute].find(stage_hash); pit != pgo.profile_facts[compute].end()) {
                    for (const PgoSpecFacts& pf : pit->second) {
                        if (!pf.user_data_consts.empty() && pf.image_classes.empty() && pf.buffer_meta.empty() &&
                            pf.image_meta.empty() &&
                            user_data_consts_match_live(pf.user_data_consts, live_cmask, live_cvals)) {
                            witness_facts.user_data_consts = pf.user_data_consts;
                            matched_profile_const = true;
                            break;
                        }
                    }
                }
                if (!matched_profile_const) {
                    auto& tracker = pgo.const_trackers[compute ? 1u : 0u][stage_hash];
                    const uint32_t prev_vol = tracker.volatile_mask;
                    const uint32_t stable_mask = tracker.observe(live_cmask, live_cvals);
                    const uint32_t newly_vol = tracker.volatile_mask & ~prev_vol;
                    if (newly_vol != 0u) {
                        pgo.user_const_disqualified.fetch_add(uint64_t(std::popcount(newly_vol)),
                                                              std::memory_order_relaxed);
                    }
                    witness_facts.user_data_consts.clear();
                    uint32_t sm = stable_mask;
                    while (sm) {
                        const uint32_t rd = uint32_t(std::countr_zero(sm));
                        sm &= sm - 1u;
                        witness_facts.user_data_consts.push_back({rd, ~0u, live_cvals[rd]});
                    }
                    if (witness_facts.empty()) {
                        if (had_ready_const_miss)
                            pgo.user_const_witness_misses.fetch_add(1, std::memory_order_relaxed);
                        if (!pgo.stage_stats && pgo.witness_out.empty() && !rec->has_variants &&
                            (!rec->recipe || rec->recipe->empty()) && !pgo.has_profile(compute, stage_hash))
                            const_cast<PipelineEntry*>(pso->entry.get())
                                ->pgo_eligible.store(0u, std::memory_order_release);
                        return res;
                    }
                }
            }
        }

        if (!ready_holder) {
            const uint32_t wid = pgo.interner.intern(witness_facts);
            if (!pgo.witness_out.empty())
                ++pgo.witness_counts[{compute, stage_hash, wid}];
            const GplCache::PgoState::VariantKey vk{pso->entry.get(), wid};
            auto vit = pgo.variants.find(vk);
            if (vit != pgo.variants.end()) {
                auto& v = vit->second;
                if (v.status == GplCache::PgoState::VariantStatus::Ready && v.holder && v.holder->pipeline) {
                    v.holder->retain();
                    ready_holder = v.holder;
                    if constexpr (LogStages)
                        ++stage->ready;
                    pgo.ready_hits.fetch_add(1, std::memory_order_relaxed);
                    if (!witness_facts.user_data_consts.empty()) {
                        pgo.user_const_ready_hits.fetch_add(1, std::memory_order_relaxed);
                        res.witnessed_const_mask = user_data_consts_mask(witness_facts.user_data_consts);
                        repeat_as(PgoRepeat::ReadyUserConst);
                    } else {
                        repeat_as(PgoRepeat::Ready);
                    }
                } else if (v.status == GplCache::PgoState::VariantStatus::Pending) {
                    if (had_ready_const_miss)
                        pgo.user_const_witness_misses.fetch_add(1, std::memory_order_relaxed);
                    pgo.pending_hits.fetch_add(1, std::memory_order_relaxed);
                    repeat_as(PgoRepeat::Pending);
                } else if (v.status == GplCache::PgoState::VariantStatus::MissingInStore) {
                    if (had_ready_const_miss)
                        pgo.user_const_witness_misses.fetch_add(1, std::memory_order_relaxed);
                    repeat_as(PgoRepeat::Complete);
                } else {
                    if (had_ready_const_miss)
                        pgo.user_const_witness_misses.fetch_add(1, std::memory_order_relaxed);
                    res.repeat = PgoRepeat::None; // the backoff counts lookups
                    pgo.failure_hits.fetch_add(1, std::memory_order_relaxed);
                    if (v.failed_attempts < GplCache::PgoState::kMaxFailedAttempts) {
                        if (v.backoff_remaining > 0) {
                            --v.backoff_remaining;
                        } else if (!pgo.stop_worker &&
                                   pgo_enqueue_variant_locked(
                                       pgo, pso, rec, wid, witness_facts,
                                       !pgo_matches_profile(pgo, compute, stage_hash, witness_facts))) {
                            v.status = GplCache::PgoState::VariantStatus::Pending;
                        }
                    }
                }
            } else {
                if (had_ready_const_miss)
                    pgo.user_const_witness_misses.fetch_add(1, std::memory_order_relaxed);
                // Deferred GPL materialization publishes the PR and VI handles before setting ready.
                if (rec->use_gpl && !pso->entry->ready.load(std::memory_order_acquire))
                    return res;
                const bool in_profile = pgo_matches_profile(pgo, compute, stage_hash, witness_facts);
                bool should_admit = in_profile || pgo.restore_only;
                if (!should_admit && !pgo_profile_only_locked(pgo)) {
                    auto& obs = pgo.online_obs[stage_hash][wid];
                    if (obs < pgo.online_admit_threshold)
                        ++obs;
                    should_admit = obs >= pgo.online_admit_threshold;
                }
                if (!should_admit && !in_profile && !pgo.restore_only && !pgo_profile_only_locked(pgo))
                    res.repeat = PgoRepeat::None; // an online observation was counted
                if (should_admit && !pgo.stop_worker) {
                    auto& admitted_set = pgo.stage_admitted[stage_hash];
                    if (!pgo.restore_only && admitted_set.find(wid) == admitted_set.end() &&
                        admitted_set.size() >= GplCache::PgoState::kMaxVariantsPerStage) {
                        if constexpr (LogStages)
                            ++stage->cap_rejected;
                        pgo.cap_rejected.fetch_add(1, std::memory_order_relaxed);
                        res.repeat = PgoRepeat::None; // counted per lookup
                    } else if (pgo_enqueue_variant_locked(pgo, pso, rec, wid, witness_facts, !in_profile)) {
                        admitted_set.insert(wid);
                        pgo.variants.emplace(vk, GplCache::PgoState::VariantEntry{
                                                     GplCache::PgoState::VariantStatus::Pending, nullptr, 0, 0});
                        rec->has_variants = true;
                        pgo.variant_count.fetch_add(1, std::memory_order_release);
                        pgo.active_work.store(true, std::memory_order_release);
                        const_cast<PipelineEntry*>(pso->entry.get())->pgo_eligible.store(1u, std::memory_order_release);
                        if constexpr (LogStages)
                            ++stage->admitted;
                        pgo.admitted.fetch_add(1, std::memory_order_relaxed);
                        pgo.pending_hits.fetch_add(1, std::memory_order_relaxed);
                        repeat_as(PgoRepeat::Pending); // the next identical lookup finds it pending
                    } else if (pgo.restore_only) {
                        if (pgo.variants.size() < 65536u) {
                            pgo.variants.emplace(
                                vk, GplCache::PgoState::VariantEntry{GplCache::PgoState::VariantStatus::MissingInStore,
                                                                     nullptr, 0, 0});
                        }
                    } else if constexpr (LogStages) {
                        ++stage->queue_full;
                    }
                }
            }
        }
    }

    if (ready_holder) {
        res.pipeline = ready_holder->pipeline;
        res.lifetime_pin = ready_holder;
        res.specialized = true;
    }
    return res;
}

bool pipeline_pgo_active(const void* com_pso) noexcept {
    if (!pgo_specialize_enabled() || pgo_force_generic_active() || !com_pso)
        return false;
    const auto* pso = static_cast<const XsPipelineState*>(com_pso);
    if (!pso->dev || !pso->entry || !pso->dev->gpl_cache)
        return false;
    GplCache::PgoState* pgo_ptr = pso->dev->gpl_cache->pgo.load(std::memory_order_acquire);
    if (!pgo_ptr)
        return false;
    return pgo_ptr->active_work.load(std::memory_order_acquire) &&
           pso->entry->pgo_eligible.load(std::memory_order_acquire);
}

SpecializedPipelineResult lookup_specialized_pipeline(const void* com_pso, bool compute, const RootBinder& binder) {
    if (!pgo_specialize_enabled() || pgo_force_generic_active() || !com_pso)
        return {};
    const auto* pso = static_cast<const XsPipelineState*>(com_pso);
    if (!pso->dev || !pso->entry || !pso->dev->gpl_cache || !pgo_user_data_const_enabled(pso->dev))
        return {};
    GplCache::PgoState* pgo_ptr = pso->dev->gpl_cache->pgo.load(std::memory_order_acquire);
    if (!pgo_ptr)
        return {};
    GplCache::PgoState& pgo = *pgo_ptr;
    // Device-level lock-free fast exit: zero witness capture and zero pgo.mu contention when no PGO work is active.
    if (!pgo.active_work.load(std::memory_order_acquire))
        return {};
    // Per-PSO lock-free eligibility check: bypasses the root-constant lookup for
    // PSOs with no matching profile entry, no stored PGO variant, and no active online discovery/witness recording.
    if (!pso->entry->pgo_eligible.load(std::memory_order_acquire))
        return {};
    if (pgo.stage_stats) [[unlikely]]
        return lookup_pgo_variant<true>(pgo, pso, compute, binder);
    return lookup_pgo_variant<false>(pgo, pso, compute, binder);
}

void count_repeated_pgo_lookups(const void* com_pso, const uint32_t (&counts)[kPgoRepeatKinds]) noexcept {
    const auto* pso = static_cast<const XsPipelineState*>(com_pso);
    if (!pso || !pso->dev || !pso->dev->gpl_cache || !pso->dev->gpl_cache->pgo)
        return;
    GplCache::PgoState& pgo = *pso->dev->gpl_cache->pgo;
    auto n = [&](PgoRepeat r) { return uint64_t(counts[uint32_t(r)]); };
    const uint64_t ready_udc = n(PgoRepeat::ReadyUserConst);
    const uint64_t ready_all = n(PgoRepeat::Ready) + ready_udc;
    const uint64_t complete = n(PgoRepeat::Complete) + ready_all + n(PgoRepeat::Pending);
    if (const uint64_t all = complete + n(PgoRepeat::Missing) + n(PgoRepeat::Mismatch))
        pgo.lookups.fetch_add(all, std::memory_order_relaxed);
    if (n(PgoRepeat::Missing))
        pgo.witness_missing.fetch_add(n(PgoRepeat::Missing), std::memory_order_relaxed);
    if (n(PgoRepeat::Mismatch))
        pgo.witness_mismatch.fetch_add(n(PgoRepeat::Mismatch), std::memory_order_relaxed);
    if (complete)
        pgo.witness_complete.fetch_add(complete, std::memory_order_relaxed);
    if (ready_all)
        pgo.ready_hits.fetch_add(ready_all, std::memory_order_relaxed);
    if (ready_udc)
        pgo.user_const_ready_hits.fetch_add(ready_udc, std::memory_order_relaxed);
    if (n(PgoRepeat::Pending))
        pgo.pending_hits.fetch_add(n(PgoRepeat::Pending), std::memory_order_relaxed);
}

size_t load_pgo_profile(void* com_device, const std::string& path) {
    auto* dev = static_cast<XsDevice*>(com_device);
    GplCache::PgoState* pgo = ensure_pgo_state(dev);
    return pgo ? pgo_load_profile_into(dev, *pgo, path) : 0;
}

PgoSpecStats device_pgo_stats(void* com_device) noexcept {
    const auto* dev = static_cast<const XsDevice*>(com_device);
    if (!dev || !dev->gpl_cache || !dev->gpl_cache->pgo)
        return {};
    const GplCache::PgoState& pgo = *dev->gpl_cache->pgo;
    return {
        pgo.lookups.load(std::memory_order_relaxed),
        pgo.witness_complete.load(std::memory_order_relaxed),
        pgo.witness_missing.load(std::memory_order_relaxed),
        pgo.witness_mismatch.load(std::memory_order_relaxed),
        pgo.ready_hits.load(std::memory_order_relaxed),
        pgo.pending_hits.load(std::memory_order_relaxed),
        pgo.failure_hits.load(std::memory_order_relaxed),
        pgo.admitted.load(std::memory_order_relaxed),
        pgo.built.load(std::memory_order_relaxed),
        pgo.build_failures.load(std::memory_order_relaxed),
        pgo.cap_rejected.load(std::memory_order_relaxed),
        pgo.profile_entries.load(std::memory_order_relaxed),
        pgo.user_const_built.load(std::memory_order_relaxed),
        pgo.user_const_ready_hits.load(std::memory_order_relaxed),
        pgo.user_const_witness_misses.load(std::memory_order_relaxed),
        pgo.user_const_disqualified.load(std::memory_order_relaxed),
    };
}

static std::string format_pgo_stage_stats(GplCache::PgoState& pgo) {
    using Row = std::pair<uint64_t, GplCache::PgoState::StageStats>;
    std::vector<Row> rows;
    {
        std::lock_guard lk(pgo.mu);
        auto& stages = *pgo.stage_stats;
        // A pixel stage can have multiple recipes for different render-target and blending modes.
        for (const auto& [key, recipe] : pgo.stage_recipes) {
            if (!recipe)
                continue;
            if (auto it = stages.find(key.stage_hash); it != stages.end()) {
                auto& s = it->second;
                s.img_cls = std::max(s.img_cls, recipe->image_class_slots.size());
                s.buf_meta = std::max(s.buf_meta, recipe->buffer_meta_slots.size());
                s.img_meta = std::max(s.img_meta, recipe->image_meta_slots.size());
            }
        }
        rows.assign(stages.begin(), stages.end());
    }
    const size_t count = std::min<size_t>(30, rows.size());
    std::partial_sort(rows.begin(), rows.begin() + count, rows.end(), [](const Row& a, const Row& b) {
        if (a.second.lookups() == b.second.lookups())
            return a.first < b.first;
        return a.second.lookups() > b.second.lookups();
    });
    std::string report;
    for (size_t i = 0; i < count; ++i) {
        const auto& [hash, s] = rows[i];
        char line[512];
        std::snprintf(line, sizeof line,
                      "[pgo-stage] stage=%s hash=0x%016llx lookups=%llu ready=%llu complete=%llu "
                      "missing=%llu mismatch=%llu admitted=%llu built=%llu cap_rej=%llu queue_full=%llu "
                      "img_cls=%zu buf_meta=%zu img_meta=%zu\n",
                      s.compute ? "CS" : "PS", static_cast<unsigned long long>(hash), s.lookups(), s.ready, s.complete,
                      s.missing, s.mismatch, s.admitted, s.built, s.cap_rejected, s.queue_full, s.img_cls, s.buf_meta,
                      s.img_meta);
        report += line;
    }
    return report;
}

void log_pgo_stats(void* com_device) {
    const auto* dev = com_device ? static_cast<const XsDevice*>(com_device) : active_com_device();
    if (!dev || !dev->gpl_cache || !dev->gpl_cache->pgo)
        return;
    GplCache::PgoState& pgo = *dev->gpl_cache->pgo;
    const PgoSpecStats s = device_pgo_stats(const_cast<XsDevice*>(dev));
    if (s.lookups == 0 && s.admitted == 0 && s.profile_entries == 0 && pgo.witness_out.empty())
        return;
    if (pgo.stats_logged.exchange(true, std::memory_order_acq_rel))
        return;
    if (!pgo.witness_out.empty()) {
        std::vector<PgoWitness> rows;
        {
            std::lock_guard lk(pgo.mu);
            for (const auto& [key, count] : pgo.witness_counts) {
                auto [compute, hash, id] = key;
                rows.push_back({compute, hash, count, pgo.interner.table[id]});
            }
        }
        if (!merge_witness_file(pgo.witness_out, std::move(rows))) {
            char q[256];
            DIAG(gfx_pgo_witness_io, "op=merge path=%s", diag::quote(q, sizeof q, pgo.witness_out.c_str()));
        }
    }
    const uint64_t sub_mm = dev->ctx ? dev->ctx->descriptor_heaps().submit_witness_mismatches() : 0;
    const uint64_t backfilled = pgo.sidecars_backfilled.load(std::memory_order_relaxed);
    const size_t threads = dev->gpl_cache ? dev->gpl_cache->scheduler.stats().active_budget : 0u;
    char line[640];
    const int n = std::snprintf(
        line, sizeof line,
        "[pgo-spec] lookups=%llu complete=%llu missing=%llu mismatch=%llu pending=%llu ready=%llu "
        "admitted=%llu built=%llu failed=%llu cap_rejected=%llu submit_mismatch=%llu profile=%llu "
        "backfilled=%llu threads=%zu",
        static_cast<unsigned long long>(s.lookups), static_cast<unsigned long long>(s.witness_complete),
        static_cast<unsigned long long>(s.witness_missing), static_cast<unsigned long long>(s.witness_mismatch),
        static_cast<unsigned long long>(s.pending_hits), static_cast<unsigned long long>(s.ready_hits),
        static_cast<unsigned long long>(s.admitted), static_cast<unsigned long long>(s.built),
        static_cast<unsigned long long>(s.build_failures), static_cast<unsigned long long>(s.cap_rejected),
        static_cast<unsigned long long>(sub_mm), static_cast<unsigned long long>(s.profile_entries),
        static_cast<unsigned long long>(backfilled), threads);
    std::string summary(line, n > 0 ? size_t(std::min<int>(n, int(sizeof(line) - 1))) : 0u);
    if (pgo_user_data_const_enabled(dev) || s.user_const_built || s.user_const_ready_hits ||
        s.user_const_witness_misses || s.user_const_disqualified) {
        char ubuf[160];
        std::snprintf(ubuf, sizeof ubuf, " udc_built=%llu udc_hits=%llu udc_miss=%llu udc_disq=%llu",
                      static_cast<unsigned long long>(s.user_const_built),
                      static_cast<unsigned long long>(s.user_const_ready_hits),
                      static_cast<unsigned long long>(s.user_const_witness_misses),
                      static_cast<unsigned long long>(s.user_const_disqualified));
        summary += ubuf;
    }
    summary += '\n';
    const std::string stages = pgo.stage_stats ? format_pgo_stage_stats(pgo) : std::string{};
    emit_log_and_stderr(summary + stages);
}

void wait_pgo_specializations_for_test(void* com_device) {
    auto* dev = static_cast<XsDevice*>(com_device);
    if (!dev || !dev->gpl_cache)
        return;
    dev->gpl_cache->scheduler.wait_kinds({PipelineJobKind::PgoVariant});
}

size_t set_pgo_queue_limit_for_test(void* com_device, size_t limit) {
    auto& pgo = *ensure_pgo_state(static_cast<XsDevice*>(com_device));
    std::lock_guard lk(pgo.mu);
    return std::exchange(pgo.max_pending_online_jobs, limit);
}

void set_pgo_online_admit_threshold_for_test(void* com_device, uint32_t threshold) {
    auto* dev = static_cast<XsDevice*>(com_device);
    GplCache::PgoState* pgo = ensure_pgo_state(dev);
    if (!pgo)
        return;
    std::lock_guard lk(pgo->mu);
    pgo->online_admit_threshold = std::max(1u, threshold);
}

} // namespace host::gfx
