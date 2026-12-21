#pragma once

// Internal PGO state and cross-unit declarations shared by d3d12_pipelines_pgo.cpp and d3d12_pipelines_pgo_io.cpp.

#ifdef __linux__
#include <pthread.h>
#endif
#include <shared_mutex>

#include "gfx/d3d12_pipelines_internal.h"

namespace host::gfx {

// Writer-preferring SharedMutex (S4): glibc's default pthread_rwlock (used by std::shared_mutex) prefers readers and
// can starve exclusive writers (PGO workers publishing variants or new-witness inserts) under heavy subrender reader
// traffic. PTHREAD_RWLOCK_PREFER_WRITER_NONRECURSIVE_NP guarantees bounded writer latency while allowing concurrent
// steady-state reads.
#ifdef __linux__
class WriterPreferringSharedMutex {
  public:
    WriterPreferringSharedMutex() {
        pthread_rwlockattr_t attr;
        pthread_rwlockattr_init(&attr);
        pthread_rwlockattr_setkind_np(&attr, PTHREAD_RWLOCK_PREFER_WRITER_NONRECURSIVE_NP);
        pthread_rwlock_init(&rw_, &attr);
        pthread_rwlockattr_destroy(&attr);
    }
    ~WriterPreferringSharedMutex() { pthread_rwlock_destroy(&rw_); }
    WriterPreferringSharedMutex(const WriterPreferringSharedMutex&) = delete;
    WriterPreferringSharedMutex& operator=(const WriterPreferringSharedMutex&) = delete;

    void lock() { pthread_rwlock_wrlock(&rw_); }
    bool try_lock() { return pthread_rwlock_trywrlock(&rw_) == 0; }
    void unlock() { pthread_rwlock_unlock(&rw_); }
    void lock_shared() { pthread_rwlock_rdlock(&rw_); }
    bool try_lock_shared() { return pthread_rwlock_tryrdlock(&rw_) == 0; }
    void unlock_shared() { pthread_rwlock_unlock(&rw_); }

  private:
    pthread_rwlock_t rw_{};
};
#else
using WriterPreferringSharedMutex = std::shared_mutex;
#endif

namespace pipeline_detail {} // namespace pipeline_detail

class SpecializedPipelineHolder final : public HostObject {
  public:
    VkDevice device = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    std::shared_ptr<GplCache::PrSlot> pr_slot;
    std::shared_ptr<GplCache::FsSlot> fs_slot;
    uint64_t spirv_hash = 0;

    SpecializedPipelineHolder(VkDevice d, VkPipeline p, std::shared_ptr<GplCache::PrSlot> pr = {},
                              std::shared_ptr<GplCache::FsSlot> fs = {}, uint64_t spv_hash = 0)
        : device(d), pipeline(p), pr_slot(std::move(pr)), fs_slot(std::move(fs)), spirv_hash(spv_hash) {}

  private:
    ~SpecializedPipelineHolder() override {
        if (device) {
            if (pipeline)
                vkDestroyPipeline(device, pipeline, nullptr);
        }
    }
};

struct GplCache::PgoState {
    static constexpr uint32_t kMaxVariantsPerStage = 4;
    static constexpr uint32_t kDefaultOnlineAdmitThreshold = 16;
    static constexpr size_t kMaxPendingOnlineJobs = 1024;
    static constexpr uint32_t kFailureBackoffDraws = 64;
    static constexpr uint32_t kMaxFailedAttempts = 2;

    struct PgoPsoRecord {
        bool is_compute = false;
        bool use_gpl = false;
        bool mesh = false;
        bool rect_list = false;
        uint64_t pso_hash = 0;
        uint64_t stage_hash = 0;
        std::string identity;
        // Compute or Pixel source bytecode retained solely while PGO is enabled.
        std::vector<uint8_t> bytecode;
        ShaderProgramRef program() const { return {bytecode.data(), bytecode.size(), stage_hash}; }
        // Legacy recipe metadata retained for sidecar compatibility and lookup diagnostics.
        std::shared_ptr<const PgoStageRecipe> recipe;
        bool recipe_probed = false;
        bool has_variants = false;
        bool may_have_root_consts = false;
        std::vector<uint32_t> ready_const_wids; // <= kMaxVariantsPerStage ready witness IDs with user_data_consts
        StoreKey base_alias_key{};
        // GPL graphics link state
        GplCache::PrKey base_prk{};
        GplCache::FsKey base_fsk{};
        std::shared_ptr<GplCache::PrSlot> base_pr_slot;
        std::shared_ptr<GplCache::FsSlot> base_fs_slot;
        VkPipeline vi_lib = VK_NULL_HANDLE;
        VkPipeline fo_lib = VK_NULL_HANDLE;
        // Non-GPL graphics fallback state
        GraphicsPipelineDesc non_gpl_desc{};
        std::vector<uint8_t> non_gpl_stage_bytes[5];
    };

    struct WitnessInterner {
        // Bucketed by hash, always verifying full canonical vector equality on collision.
        std::unordered_map<uint64_t, std::vector<uint32_t>> buckets;
        std::vector<PgoSpecFacts> table; // 1-based: index 0 unused

        WitnessInterner() { table.emplace_back(); }

        uint32_t find(const PgoSpecFacts& canonical) const {
            const uint64_t h = GplCache::mix_pgo_facts(0xcbf29ce484222325ull, canonical);
            const auto it = buckets.find(h);
            if (it == buckets.end())
                return 0;
            for (uint32_t id : it->second)
                if (table[id] == canonical)
                    return id;
            return 0;
        }

        uint32_t intern(const PgoSpecFacts& canonical) {
            const uint64_t h = GplCache::mix_pgo_facts(0xcbf29ce484222325ull, canonical);
            auto& bucket = buckets[h];
            for (uint32_t id : bucket)
                if (table[id] == canonical)
                    return id;
            const uint32_t id = uint32_t(table.size());
            table.push_back(canonical);
            bucket.push_back(id);
            return id;
        }
    };

    struct VariantKey {
        const PipelineEntry* entry = nullptr;
        uint32_t witness_id = 0;
        bool operator==(const VariantKey&) const = default;
    };
    struct VariantKeyHash {
        size_t operator()(const VariantKey& k) const noexcept {
            const uint64_t p = reinterpret_cast<uintptr_t>(k.entry);
            return size_t(GplCache::mix(p, uint64_t(k.witness_id)));
        }
    };
    enum class VariantStatus : uint8_t { Pending, Ready, Failed, MissingInStore };
    struct VariantEntry {
        VariantStatus status = VariantStatus::Pending;
        SpecializedPipelineHolder* holder = nullptr; // owned 1 ref by PgoState
        uint32_t failed_attempts = 0;
        uint32_t backoff_remaining = 0;
    };

    struct Job {
        const PipelineEntry* entry = nullptr;
        std::shared_ptr<PgoPsoRecord> rec;
        uint32_t witness_id = 0;
        PgoSpecFacts facts;
    };

    struct StageRecipeKey {
        bool is_compute = false;
        uint64_t stage_hash = 0;
        bool dual_src_blend = false;
        uint8_t full_precision_rt_mask = 0;
        bool operator==(const StageRecipeKey&) const = default;
    };
    struct StageRecipeKeyHash {
        size_t operator()(const StageRecipeKey& k) const noexcept {
            const uint64_t flags =
                uint64_t(k.is_compute) | (uint64_t(k.dual_src_blend) << 1) | (uint64_t(k.full_precision_rt_mask) << 2);
            return size_t(GplCache::mix(k.stage_hash, flags));
        }
    };

    struct StageStats {
        bool compute = false;
        unsigned long long complete = 0, missing = 0, mismatch = 0, ready = 0;
        unsigned long long admitted = 0, built = 0, cap_rejected = 0, queue_full = 0;
        size_t img_cls = 0, buf_meta = 0, img_meta = 0;
        auto lookups() const { return complete + missing + mismatch; }
    };
    using StageStatsMap = std::unordered_map<uint64_t, StageStats>;
    std::unique_ptr<StageStatsMap> stage_stats; // allocated only for GFX_PGO_LOG_STAGES=1, guarded by mu

    WriterPreferringSharedMutex mu;
    std::unordered_map<const PipelineEntry*, std::shared_ptr<PgoPsoRecord>> psos;
    std::unordered_map<StageRecipeKey, std::shared_ptr<const PgoStageRecipe>, StageRecipeKeyHash> stage_recipes;
    WitnessInterner interner;
    std::unordered_map<VariantKey, VariantEntry, VariantKeyHash> variants;
    // Bounded per-stage root-constant distinct-value tracker for zero-readback Tier-1 PGO (`pgo_user_data_const`).
    // Any dword that observes > kMaxDistinctValues distinct values is permanently marked volatile and excluded from
    // online specialization so per-dispatch counters/instance IDs can never trigger cold compile storms.
    struct ConstDwordTracker {
        static constexpr uint32_t kMaxDistinctValues = 4;
        struct Slot {
            static constexpr uint8_t kVolatile = 0xffu;
            uint32_t values[kMaxDistinctValues] = {};
            uint8_t count = 0; // 0..kMaxDistinctValues, or kVolatile
        };
        std::array<Slot, kMaxRootArgumentDwords> slots{};
        uint32_t volatile_mask = 0;
        uint64_t total_obs = 0;

        uint32_t observe(uint32_t live_const_mask, const uint32_t live_vals[kMaxRootArgumentDwords]) noexcept {
            ++total_obs;
            uint32_t stable_mask = live_const_mask & ~volatile_mask;
            uint32_t m = stable_mask;
            while (m) {
                const uint32_t rd = uint32_t(std::countr_zero(m));
                m &= m - 1u;
                Slot& s = slots[rd];
                if (s.count == Slot::kVolatile) {
                    volatile_mask |= (1u << rd);
                    stable_mask &= ~(1u << rd);
                    continue;
                }
                const uint32_t v = live_vals[rd];
                bool found = false;
                for (uint8_t k = 0; k < s.count; ++k) {
                    if (s.values[k] == v) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    if (s.count < kMaxDistinctValues) {
                        s.values[s.count++] = v;
                    } else {
                        s.count = Slot::kVolatile;
                        volatile_mask |= (1u << rd);
                        stable_mask &= ~(1u << rd);
                    }
                }
            }
            return stable_mask;
        }
    };
    std::array<std::unordered_map<uint64_t, ConstDwordTracker>, 2> const_trackers; // indexed by is_compute
    std::unordered_map<uint64_t, std::unordered_set<uint32_t>> stage_admitted;
    std::unordered_map<uint64_t, std::unordered_map<uint32_t, uint32_t>> online_obs;
    using Profile = std::unordered_map<uint64_t, std::vector<PgoSpecFacts>>;
    std::array<Profile, 2> profile_facts; // full witnesses, indexed by is_compute
    bool has_profile(bool compute, uint64_t hash) const { return profile_facts[compute].contains(hash); }
    // Count every complete lookup (including ready hits) only when a witness file was requested.
    std::string witness_out;
    std::map<std::tuple<bool, uint64_t, uint32_t>, uint64_t> witness_counts;
    // From the device's PgoConfig when the state is made (ensure_pgo_state).
    bool restore_only = true;
    bool online_admit = false;
    uint32_t online_admit_threshold = kDefaultOnlineAdmitThreshold;
    size_t max_pending_online_jobs = kMaxPendingOnlineJobs;

    std::atomic<size_t> pending_cold_jobs{0};
    bool stop_worker = false;

    std::atomic<uint64_t> lookups{0};
    std::atomic<uint64_t> witness_complete{0};
    std::atomic<uint64_t> witness_missing{0};
    std::atomic<uint64_t> witness_mismatch{0};
    std::atomic<uint64_t> ready_hits{0};
    std::atomic<uint64_t> pending_hits{0};
    std::atomic<uint64_t> failure_hits{0};
    std::atomic<uint64_t> admitted{0};
    std::atomic<uint64_t> built{0};
    std::atomic<uint64_t> build_failures{0};
    std::atomic<uint64_t> cap_rejected{0};
    std::atomic<uint64_t> profile_entries{0};
    std::atomic<uint64_t> sidecars_backfilled{0};
    std::atomic<uint64_t> user_const_built{0};
    std::atomic<uint64_t> user_const_ready_hits{0};
    std::atomic<uint64_t> user_const_witness_misses{0};
    std::atomic<uint64_t> user_const_disqualified{0};
    std::atomic<uint64_t> variant_count{0};
    std::atomic<bool> store_has_pgo{false};
    std::atomic<bool> active_work{false};
    std::atomic<bool> stats_logged{false};
};

namespace pipeline_detail {

extern std::atomic<int> g_pgo_override;

inline bool pgo_user_data_const_enabled(const XsDevice* dev) noexcept {
    return dev && dev->ctx && dev->ctx->pgo_user_data_const_enabled();
}

bool canonicalize_image_class_facts(std::vector<ImageClassFact>& facts) noexcept;
bool canonicalize_buffer_meta_facts(std::vector<BufferMetaFact>& facts) noexcept;
bool canonicalize_image_meta_facts(std::vector<ImageMetaFact>& facts) noexcept;
bool canonicalize_user_data_const_facts(std::vector<UserDataConstFact>& facts) noexcept;
bool canonicalize_pgo_facts(PgoSpecFacts& facts) noexcept;
bool user_data_consts_match_live(const std::vector<UserDataConstFact>& facts, uint32_t live_const_mask,
                                 const uint32_t live_values[kMaxRootArgumentDwords]) noexcept;
uint32_t user_data_consts_mask(const std::vector<UserDataConstFact>& facts) noexcept;
GplCache::PgoState::StageRecipeKey pgo_stage_recipe_key(const GplCache::PgoState::PgoPsoRecord& rec) noexcept;
GplCache::PgoState* ensure_pgo_state(XsDevice* dev);
VkPipeline pgo_build_specialized_compute(XsDevice* dev, const ShaderProgramRef& program, std::string_view name,
                                         const PgoSpecFacts& facts, bool restore_only,
                                         uint64_t* out_spirv_hash = nullptr);
GplCache::FsKey pgo_fs_key(const GplCache::FsKey& base, const PgoSpecFacts& facts);
void pgo_build_fragment_library(XsDevice* dev, const ShaderProgramRef& program, std::string_view name,
                                const PgoSpecFacts& facts, const GplCache::FsKey& spec_fsk, GplCache::FsSlot& slot,
                                bool restore_only);
void pgo_build_specialized_graphics_gpl(XsDevice* dev, const GplCache::PgoState::PgoPsoRecord& rec,
                                        const PgoSpecFacts& facts, SpecializedPipelineHolder*& out_holder,
                                        bool restore_only);
void pgo_build_specialized_graphics_non_gpl(XsDevice* dev, const GplCache::PgoState::PgoPsoRecord& rec,
                                            const PgoSpecFacts& facts, SpecializedPipelineHolder*& out_holder);
bool pgo_submit_scheduler_job(XsDevice* dev, GplCache::PgoState& pgo, GplCache::PgoState::Job job, bool warm_restore,
                              bool count_cold);
bool pgo_profile_only_locked(const GplCache::PgoState& pgo) noexcept;
StoreKey pgo_store_any_marker_key(uint64_t translator_version) noexcept;
StoreKey pgo_stage_marker_key(bool is_compute, uint64_t stage_hash, uint64_t translator_version) noexcept;
void pgo_mark_store_stage(PipelineBinaryStore* store, bool is_compute, uint64_t stage_hash,
                          const StoreKey& content_key);
void pgo_recompute_active_work_locked(GplCache::PgoState& pgo) noexcept;
void pgo_publish_entry_state_locked(const XsDevice* dev, GplCache::PgoState& pgo, const PipelineEntry* entry,
                                    const GplCache::PgoState::PgoPsoRecord& rec);
void pgo_refresh_all_entries_locked(XsDevice* dev, GplCache::PgoState& pgo);

bool merge_witness_file(const std::string& path, std::vector<PgoWitness> rows);
size_t pgo_load_profile_into(XsDevice* dev, GplCache::PgoState& pgo, const std::string& path);

} // namespace pipeline_detail

} // namespace host::gfx
