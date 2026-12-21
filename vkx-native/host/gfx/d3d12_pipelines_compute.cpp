#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "diag/diag.h"
#include "diag/game_phases.h"
#include "gfx/d3d12_pipelines_internal.h"
#include "gfx/d3d12_pipelines_pgo_internal.h"
#include "gfx/rt_registry.h"
#include "gfx/storage_twin.h"
#include "os/thread.h"

#include "census/spv_census.h"
#include "gfx/vk_census.h"
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace host::gfx {

VkPipeline pipeline_heap_trace(const void* com_pso) {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    if (!p || !p->dev || !p->entry || !p->entry->heap_trace)
        return VK_NULL_HANDLE;
    auto& entry = *p->entry;
    auto& trace = *entry.heap_trace;
    if (!entry.compute)
        return trace.pipeline;
    std::call_once(trace.build, [&] {
        XsDevice* dev = p->dev;
        ProgramTranslation t;
        std::string why;
        if (dev->ctx->native_buffer_caps().max_push_data_size < xlat::kHeapTracePushOffset + sizeof(uint64_t))
            why = "insufficient push data for heap trace";
        else if (!find_translation(entry.program_hash, trace.bytecode->data(), trace.bytecode->size(),
                                   make_translation_context(dev), t))
            why = t.refusal.empty() ? "heap trace translation unavailable" : t.refusal;
        else if (xlat::instrument_heap_trace(t.spirv, xlat::kHeapTracePushOffset, why))
            trace.pipeline = dev->ctx->create_heap_compute_pipeline(t, why, VK_NULL_HANDLE, entry.identity);
        trace.bytecode.reset();
        if (!trace.pipeline) {
            char quoted[512];
            DIAG(gpu_vk_error, "operation=dispatch_packet_trace text=%s",
                 diag::quote(quoted, sizeof quoted, why.c_str()));
        }
    });
    return trace.pipeline;
}

// perf-frametime gate 67: census variants are built by one low-priority background thread, queued at creation.
namespace {
struct CensusBuildQueue {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::pair<XsDevice*, std::shared_ptr<PipelineEntry>>> jobs;
    bool worker = false;
    uint64_t built = 0, failed = 0;
};
CensusBuildQueue& cbq() {
    static CensusBuildQueue* q = new CensusBuildQueue();
    return *q;
}
void census_build_worker() {
    setpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)), 10);
    CensusBuildQueue& q = cbq();
    for (;;) {
        std::pair<XsDevice*, std::shared_ptr<PipelineEntry>> job;
        {
            std::unique_lock<std::mutex> lk(q.mu);
            q.cv.wait(lk, [&] { return !q.jobs.empty(); });
            job = std::move(q.jobs.front());
            q.jobs.pop_front();
        }
        XsDevice* dev = job.first;
        PipelineEntry& entry = *job.second;
        auto& c = *entry.census;
        ProgramTranslation t;
        std::string why;
        VkPipeline pipe = VK_NULL_HANDLE;
        if (dev->ctx->native_buffer_caps().max_push_data_size < xlat::CensusLayout::kPushOffset + sizeof(uint64_t))
            why = "insufficient push data for the census";
        else if (!find_translation(entry.program_hash, c.bytecode->data(), c.bytecode->size(),
                                   make_translation_context(dev), t))
            why = t.refusal.empty() ? "translation unavailable" : t.refusal;
        else if (xlat::instrument_census(t.spirv, why))
            pipe = dev->ctx->create_heap_compute_pipeline(t, why, VK_NULL_HANDLE, entry.identity);
        c.bytecode.reset();
        entry.census_pipeline.store(pipe, std::memory_order_release);
        std::lock_guard<std::mutex> lk(q.mu);
        ++(pipe ? q.built : q.failed);
        if (!pipe && q.failed <= 16)
            std::fprintf(stderr, "[gfx] census variant for %s: %s\n", entry.identity.c_str(), why.c_str());
        if ((q.built + q.failed) % 500 == 0)
            std::fprintf(stderr, "[gfx] census variants: %llu built, %llu failed, %zu queued\n",
                         static_cast<unsigned long long>(q.built), static_cast<unsigned long long>(q.failed),
                         q.jobs.size());
    }
}
} // namespace

void census_request(const void* com_pso) {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    if (!p || !p->dev || !p->entry || !p->entry->census || p->entry->census_requested.exchange(true))
        return;
    CensusBuildQueue& q = cbq();
    std::lock_guard<std::mutex> lk(q.mu);
    q.jobs.emplace_back(p->dev, p->entry);
    if (!q.worker) { // three low-priority builders (gameplay is GPU-bound; loading is over by the lead-in)
        q.worker = true;
        for (int k = 0; k < 3; ++k)
            std::thread(census_build_worker).detach();
    }
    q.cv.notify_one();
}

VkPipeline pipeline_census_gfx(const void* com_pso) {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    return p && p->entry ? p->entry->census_gfx : VK_NULL_HANDLE;
}
VkPipeline pipeline_census(const void* com_pso) {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    if (!p || !p->entry || !p->entry->census)
        return VK_NULL_HANDLE;
    return p->entry->census_pipeline.load(std::memory_order_acquire);
}

namespace pipeline_detail {

ComputeBuildOutcome compile_or_restore_compute(XsDevice* dev, uint64_t prog_hash, const void* guest_ptr,
                                               uint64_t prog_size, const std::string& identity,
                                               std::string_view compile_name, bool allow_prewarm,
                                               std::chrono::steady_clock::duration& t_driver, bool record_pgo_sidecar,
                                               bool skip_restore) {
    ComputeBuildOutcome out{};
    // DIAGNOSTIC (perf-frametime): GFX_PIPELINE_STATS_HASHES=<hex,...> compiles these programs fresh (no restore,
    // no prewarm) with executable statistics captured and printed (vk_pipelines.cpp).
    if (const char* list = std::getenv("GFX_PIPELINE_STATS_HASHES")) {
        char want[24];
        std::snprintf(want, sizeof want, "%016llx", static_cast<unsigned long long>(prog_hash));
        if (std::strstr(list, want)) {
            skip_restore = true;
            allow_prewarm = false;
            g_pipeline_stats_hash = prog_hash;
        }
    }
    if (__builtin_expect(is_program_passed_over(prog_hash), 0)) {
        out.refusal = "compute pipeline (device slot 62): no translated GPU program for " + identity + ": " +
                      kPassOverRefusalMessage;
        return out;
    }
    const StoreKey cs_skey = store_key_compute(prog_hash, prog_size);
    if (allow_prewarm) {
        GplCache::PrewarmedCompute pw{};
        if (try_claim_prewarmed(dev, cs_skey, pw, true)) {
            guard_sw_bvh_fallback_under_elision(dev->ctx, pw.sw_bvh_fallback, prog_hash, pw.program_id, "CS");
            remember_fault_program(pw.program_id, prog_hash);
            out.pipeline = pw.pipeline;
            std::copy(pw.console_group, pw.console_group + 3, out.console_group);
            out.root_key = pw.root_key;
            out.launch = pw.launch;
            out.native_abi = pw.native_abi;
            out.reads_thread_counts = pw.reads_thread_counts;
            out.has_global_store = pw.has_global_store;
            out.all_addresses_from_descriptors = pw.all_addresses_from_descriptors;
            out.wave_groups = pw.wave_groups;
            out.resident_bytes = pw.resident_bytes;
            out.declared_buffer_slots = std::move(pw.declared_buffer_slots);
            out.pgo_recipe = std::move(pw.pgo_recipe);
            out.pgo_known = pw.pgo_known;
            out.rt_use = pw.rt_use;
            out.image_use = pw.image_use;
            out.in_cache = true;
            out.persisted = true;
            return out;
        }
    }
    PipelineBinaryStore* store = dev->ctx->binary_store();
    const auto cs_keys = compute_aliases(cs_skey, prog_hash);
    bool cs_alias_failed = false;
    std::string restore_fail;
    if (store) {
        std::vector<uint8_t> sc_bytes;
        std::vector<PipelineBinaryBlob> blobs;
        ComputeSidecar sc;
        bool alias_present = false;
        if (store->lookup_alias(cs_keys.active, sc_bytes, blobs, &alias_present)) {
            if (!decode_compute_sidecar(sc_bytes, sc)) {
                restore_fail = "sidecar decode failed";
            } else if (!reinstall_literal_samplers(dev, sc.samplers)) {
                restore_fail = "literal sampler index mismatch";
            } else {
                guard_sw_bvh_fallback_under_elision(dev->ctx, sc.sw_bvh_fallback, prog_hash, sc.program_id, "CS");
                ComputeBinaryRestoreDesc rdesc{sc.full_subgroups, sc.required_subgroup_size, &sc.specialisation};
                rdesc.native_v1 = sc.native_abi;
                const auto t_d0 = std::chrono::steady_clock::now();
                const VkPipeline restored = dev->ctx->restore_heap_compute_pipeline(rdesc, blobs, restore_fail);
                t_driver = std::chrono::steady_clock::now() - t_d0;
                if (restored) {
                    remember_fault_program(sc.program_id, prog_hash);
                    out.pipeline = restored;
                    out.in_cache = true;
                    out.persisted = true;
                    out.resident_bytes = estimate_binary_bytes(blobs);
                    out.rt_use = sc.rt_use;
                    out.image_use = sc.image_use;
                    ++dev->gpl_cache->binary_hits;
                    std::copy(sc.console_group, sc.console_group + 3, out.console_group);
                    out.root_key = sc.root_key;
                    out.launch = sc.launch;
                    out.native_abi = sc.native_abi;
                    out.reads_thread_counts = sc.reads_thread_counts;
                    out.has_global_store = sc.has_global_store;
                    out.all_addresses_from_descriptors = sc.all_addresses_from_descriptors;
                    out.wave_groups = sc.wave_groups;
                    out.declared_buffer_slots = std::move(sc.declared_buffer_slots);
                    out.pgo_recipe = std::move(sc.pgo_recipe);
                    out.pgo_known = sc.has_pgo_section;
                    return out;
                }
            }
            cs_alias_failed = true;
            record_restore_failure(dev, "CS", identity, restore_fail);
        } else if (alias_present) {
            cs_alias_failed = true;
            record_restore_failure(dev, "CS", identity, "dangling or corrupt content record for alias");
        }
    }
    std::vector<RecordedLiteralSampler> recorded_samplers;
    ProgramTranslation t;
    TranslationContext tc = make_translation_context(dev, store ? &recorded_samplers : nullptr);
    const bool ok_tr = find_translation(prog_hash, guest_ptr, prog_size, tc, t);
    if (!ok_tr) {
        out.refusal = "compute pipeline (device slot 62): no translated GPU program for " + identity +
                      (t.refusal.empty() ? "" : ": " + t.refusal);
        return out;
    }
    guard_sw_bvh_fallback_under_elision(dev->ctx, t.sw_bvh_fallback, prog_hash, t.program_id, "CS");
    const PipelineRtUse cs_rt_use = spirv_uses_ray_query(t.spirv);
    const PipelineImageUse cs_image_use = spirv_uses_images(t.spirv);
    const bool cs_has_global_store = t.has_global_store;
    const bool cs_all_addrs_from_desc = t.all_addresses_from_descriptors;
    out.code_hash = fnv1a(t.spirv.data(), t.spirv.size() * 4);
    if (runtime_config().time_pipelines) {
        out.spec_hash = fnv1a(t.specialisation.data(), t.specialisation.size() * sizeof(t.specialisation[0]));
    }
    StoreKey cs_ckey{};
    StoreKey cs_dkey{};
    std::optional<ContentBuild> driver_build;
    std::optional<ContentBuild> content_build;
    bool cs_restore_failed = cs_alias_failed;
    GplCache* gpl = store ? &ensure_gpl_cache(dev) : nullptr;
    auto build_compute_sidecar = [&](std::vector<RecordedLiteralSampler> samplers) {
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
        sc_out.samplers = std::move(samplers);
        sc_out.declared_buffer_slots = t.declared_buffer_slots;
        if (pgo_specialize_enabled() || record_pgo_sidecar) {
            sc_out.pgo_recipe = recipe_from_translation(t);
            sc_out.has_pgo_section = true;
        }
        sc_out.rt_use = cs_rt_use;
        sc_out.image_use = cs_image_use;
        sc_out.mem_access_known = true;
        sc_out.has_global_store = cs_has_global_store;
        sc_out.all_addresses_from_descriptors = cs_all_addrs_from_desc;
        sc_out.sw_bvh_fallback = t.sw_bvh_fallback;
        return sc_out;
    };
    if (store) {
        cs_ckey = content_key_compute(t, recorded_samplers);
        cs_dkey = driver_binary_key_compute(t);
        if (skip_restore && !cs_alias_failed)
            driver_build.emplace(*gpl, cs_dkey);
        content_build.emplace(*gpl, cs_ckey);
        if (skip_restore && !cs_alias_failed) {
            std::vector<uint8_t> sc_bytes;
            ComputeSidecar sc;
            if (store->lookup_sidecar(cs_ckey, sc_bytes) && decode_compute_sidecar(sc_bytes, sc) &&
                reinstall_literal_samplers(dev, sc.samplers)) {
                remember_fault_program(t.program_id, prog_hash);
                PgoStageRecipe cs_recipe = recipe_from_translation(t);
                if ((pgo_specialize_enabled() || record_pgo_sidecar) && !sc.has_pgo_section) {
                    sc.pgo_recipe = cs_recipe;
                    sc.has_pgo_section = true;
                    sc.mem_access_known = true;
                    sc.has_global_store = cs_has_global_store;
                    sc.all_addresses_from_descriptors = cs_all_addrs_from_desc;
                    SidecarWriter sw;
                    encode_compute_sidecar(sc, sw);
                    (void)store->rewrite_sidecar(cs_ckey, sw.data(), sw.size());
                }
                out.persisted = cs_keys.put(*store, cs_ckey);
                out.in_cache = true;
                out.rt_use = cs_rt_use;
                out.image_use = cs_image_use;
                out.launch = t.launch;
                out.native_abi = t.native_abi;
                if (out.persisted)
                    ++gpl->binary_hits;
                return out;
            }
            StoreKey src_ckey{};
            if ((!t.needs_uniform_control_flow || dev->ctx->supports_uniform_control_flow()) &&
                (!t.needs_image_int64_atomics || dev->ctx->supports_image_int64_atomics()) &&
                gpl->find_driver_binary_ckey(cs_dkey, src_ckey)) {
                std::vector<uint8_t> src_sc;
                std::vector<PipelineBinaryBlob> reused_blobs;
                if (store->lookup(src_ckey, src_sc, reused_blobs) && !reused_blobs.empty()) {
                    const ComputeSidecar sc_out = build_compute_sidecar(recorded_samplers);
                    SidecarWriter sw;
                    encode_compute_sidecar(sc_out, sw);
                    if (store->put(cs_ckey, sw.data(), sw.size(), reused_blobs, false)) {
                        remember_fault_program(t.program_id, prog_hash);
                        out.persisted = cs_keys.put(*store, cs_ckey);
                        out.in_cache = true;
                        out.rt_use = cs_rt_use;
                        out.image_use = cs_image_use;
                        out.launch = t.launch;
                        out.native_abi = t.native_abi;
                        if (out.persisted)
                            ++gpl->binary_hits;
                        return out;
                    }
                }
            }
        }
        if (!cs_alias_failed) {
            std::vector<uint8_t> sc_bytes;
            std::vector<PipelineBinaryBlob> blobs;
            ComputeSidecar sc;
            if (store->lookup(cs_ckey, sc_bytes, blobs)) {
                restore_fail.clear();
                if (!decode_compute_sidecar(sc_bytes, sc)) {
                    restore_fail = "sidecar decode failed";
                } else if (!reinstall_literal_samplers(dev, sc.samplers)) {
                    restore_fail = "literal sampler index mismatch";
                } else {
                    ComputeBinaryRestoreDesc rdesc{sc.full_subgroups, sc.required_subgroup_size, &sc.specialisation};
                    rdesc.native_v1 = sc.native_abi;
                    const auto t_d0 = std::chrono::steady_clock::now();
                    const VkPipeline restored = dev->ctx->restore_heap_compute_pipeline(rdesc, blobs, restore_fail);
                    t_driver = std::chrono::steady_clock::now() - t_d0;
                    if (restored) {
                        remember_fault_program(t.program_id, prog_hash);
                        PgoStageRecipe cs_recipe = recipe_from_translation(t);
                        if ((pgo_specialize_enabled() || record_pgo_sidecar) && !sc.has_pgo_section) {
                            sc.pgo_recipe = cs_recipe;
                            sc.has_pgo_section = true;
                            sc.mem_access_known = true;
                            sc.has_global_store = cs_has_global_store;
                            sc.all_addresses_from_descriptors = cs_all_addrs_from_desc;
                            SidecarWriter sw;
                            encode_compute_sidecar(sc, sw);
                            (void)store->put(cs_ckey, sw.data(), sw.size(), blobs, /*replace=*/true);
                        }
                        out.persisted = cs_keys.put(*store, cs_ckey);
                        out.pipeline = restored;
                        out.in_cache = true;
                        out.resident_bytes = estimate_binary_bytes(blobs);
                        out.rt_use = cs_rt_use;
                        out.image_use = cs_image_use;
                        ++dev->gpl_cache->binary_hits;
                        std::copy(t.console_group, t.console_group + 3, out.console_group);
                        out.root_key = t.root_key;
                        out.launch = t.launch;
                        out.native_abi = t.native_abi;
                        out.reads_thread_counts = t.reads_thread_counts;
                        out.has_global_store = cs_has_global_store;
                        out.all_addresses_from_descriptors = cs_all_addrs_from_desc;
                        out.wave_groups = t.wave_groups;
                        out.declared_buffer_slots = std::move(t.declared_buffer_slots);
                        out.pgo_recipe = std::move(cs_recipe);
                        out.pgo_known = true;
                        return out;
                    }
                }
                cs_restore_failed = true;
                record_restore_failure(dev, "CS", identity, restore_fail);
            } else if (store->contains(cs_ckey)) {
                cs_restore_failed = true;
                record_restore_failure(dev, "CS", identity, "corrupt content record");
            }
        }
    }
    std::string why;
    std::vector<PipelineBinaryBlob> captured;
    const auto t_d0 = std::chrono::steady_clock::now();
    const VkPipeline pipe = dev->ctx->create_heap_compute_pipeline(
        t, why, dev->vk_cache, compile_name.empty() ? std::string_view(identity) : compile_name,
        runtime_config().time_pipelines ? &out.in_cache : nullptr, store ? &captured : nullptr);
    t_driver = std::chrono::steady_clock::now() - t_d0;
    if (!pipe) {
        out.refusal = "compute pipeline (device slot 62) for " + identity + ": " + why;
        return out;
    }
    out.pipeline = pipe;
    out.resident_bytes = captured.empty() ? uint64_t(t.spirv.size()) * 4ull : estimate_binary_bytes(captured);
    out.rt_use = cs_rt_use;
    out.image_use = cs_image_use;
    if (store) {
        ++gpl->binary_misses;
        if (!captured.empty()) {
            const ComputeSidecar sc_out = build_compute_sidecar(std::move(recorded_samplers));
            SidecarWriter sw;
            encode_compute_sidecar(sc_out, sw);
            if (store->put(cs_ckey, sw.data(), sw.size(), captured, cs_restore_failed)) {
                gpl->record_driver_binary_ckey(cs_dkey, cs_ckey);
                out.persisted = cs_keys.put(*store, cs_ckey);
            }
        }
    } else {
        out.persisted = true;
        save_pipeline_cache_now_and_then(dev);
    }
    std::copy(t.console_group, t.console_group + 3, out.console_group);
    out.root_key = t.root_key;
    out.launch = t.launch;
    out.native_abi = t.native_abi;
    out.reads_thread_counts = t.reads_thread_counts;
    out.has_global_store = cs_has_global_store;
    out.all_addresses_from_descriptors = cs_all_addrs_from_desc;
    out.wave_groups = t.wave_groups;
    out.declared_buffer_slots = std::move(t.declared_buffer_slots);
    out.pgo_recipe = recipe_from_translation(t);
    out.pgo_known = true;
    return out;
}

void publish_compute_outcome_locked(XsDevice* dev, PipelineEntry& entry, ComputeBuildOutcome& out) {
    if (!out.pipeline) {
        entry.refusal = std::move(out.refusal);
        entry.ready.store(true, std::memory_order_release);
        return;
    }
    entry.pipeline = out.pipeline;
    std::copy(out.console_group, out.console_group + 3, entry.console_group);
    entry.root_key = out.root_key;
    entry.launch = out.launch;
    entry.native_abi = out.native_abi;
    entry.reads_thread_counts = out.reads_thread_counts;
    entry.has_global_store = out.has_global_store;
    entry.all_addrs_from_desc.store(out.all_addresses_from_descriptors, std::memory_order_release);
    entry.wave_groups = out.wave_groups;
    entry.resident_bytes = out.resident_bytes;
    if (!out.declared_buffer_slots.empty())
        dev->ctx->set_pipeline_native_buffer_slots(&entry, out.declared_buffer_slots);
    entry.rt_use.store(out.rt_use, std::memory_order_release);
    if (out.image_use != PipelineImageUse::Unknown)
        entry.image_use.store(out.image_use, std::memory_order_release);
    if (__builtin_expect(pgo_specialize_enabled(), 0))
        pgo_update_compute_recipe(dev, &entry, out.pgo_recipe, out.pgo_known);
    // Release the retained container copy once compiled & persisted to PipelineBinaryStore.
    std::vector<uint8_t>().swap(entry.deferred_bytecode);
    ++dev->pipelines_built;
    ++dev->gpl_cache->compute_resident;
    dev->gpl_cache->compute_resident_bytes.fetch_add(out.resident_bytes, std::memory_order_relaxed);
    entry.store_compiled.store(true, std::memory_order_release);
    entry.ready.store(true, std::memory_order_release);
}

void prepare_compute_once(XsDevice* dev, PipelineEntry& entry) {
    if (entry.ready.load(std::memory_order_acquire))
        return;
    std::call_once(entry.built, [&] {
        if (entry.ready.load(std::memory_order_acquire))
            return;
        const auto t0 = std::chrono::steady_clock::now();
        std::chrono::steady_clock::duration t_driver{};
        bool in_cache = false;
        uint64_t code_hash = 0, spec_hash = 0;
        struct TimedCompute {
            const std::chrono::steady_clock::time_point& start;
            const std::chrono::steady_clock::duration& driver;
            const bool& cached;
            const uint64_t &code, &spec;
            PipelineEntry& e;
            ~TimedCompute() {
                FILE* f = runtime_config().log;
                if (!runtime_config().time_pipelines || !f)
                    return;
                using us = std::chrono::microseconds;
                char thread[32] = "?";
                os::thread_name(thread, sizeof thread);
                std::fprintf(f,
                             "[pso62] total_us=%lld driver_us=%lld built=%d cached=%d code=0x%016llx spec=0x%016llx "
                             "thread=%s %s\n",
                             static_cast<long long>(
                                 std::chrono::duration_cast<us>(std::chrono::steady_clock::now() - start).count()),
                             static_cast<long long>(std::chrono::duration_cast<us>(driver).count()),
                             e.pipeline != VK_NULL_HANDLE, int(cached), static_cast<unsigned long long>(code),
                             static_cast<unsigned long long>(spec), thread, e.identity.c_str());
            }
        } timed{t0, t_driver, in_cache, code_hash, spec_hash, entry};

        const void* ptr = entry.deferred_bytecode.empty() ? nullptr : entry.deferred_bytecode.data();
        const uint64_t sz = entry.deferred_bytecode.empty() ? entry.cs_size : uint64_t(entry.deferred_bytecode.size());
        ComputeBuildOutcome out =
            compile_or_restore_compute(dev, entry.program_hash, ptr, sz, entry.identity, {}, true, t_driver);
        in_cache = out.in_cache;
        code_hash = out.code_hash;
        spec_hash = out.spec_hash;
        publish_compute_outcome_locked(dev, entry, out);
    });
}

namespace {

// Background compute compiles persist to PipelineBinaryStore. Programs in `compute_used.bin`
// (entry.in_compute_manifest) are always kept resident because they will be dispatched during play; non-manifest
// programs (e.g. cold/fresh boot compiling ~1,004 never-dispatched resolve modules) release large or over-budget
// VkPipelines so boot draining never accumulates 20-27 GiB of driver memory.
constexpr uint64_t kDefaultSingleBgResidentBytes = 256ull * 1024ull;
constexpr uint64_t kDefaultTotalBgResidentBytes = 64ull * 1024ull * 1024ull;
std::atomic<uint64_t> g_single_bg_resident_cap{kDefaultSingleBgResidentBytes};
std::atomic<uint64_t> g_total_bg_resident_cap{kDefaultTotalBgResidentBytes};
std::atomic<bool> g_boot_drain_hook_armed{false};

void compile_compute_background(XsDevice* dev, PipelineEntry& entry) {
    if (entry.ready.load(std::memory_order_acquire))
        return;
    PipelineBinaryStore* store = dev->ctx ? dev->ctx->binary_store() : nullptr;
    // Fast path: if already compiled & persisted to store and not needed resident (non-manifest, non-urgent), stay
    // lazy.
    if (store && !entry.in_compute_manifest && !entry.urgent_dispatch.load(std::memory_order_acquire)) {
        const StoreKey cs_akey = compute_aliases(entry.cs_store_key, entry.program_hash).active;
        if (store->contains_alias(cs_akey)) {
            entry.store_compiled.store(true, std::memory_order_release);
            return;
        }
    }
    // If Close already promoted this entry, or no binary store is active, compile directly into entry.pipeline.
    // Translator refusals stay stored on entry.refusal and surface only if the program is actually dispatched.
    if (entry.urgent_dispatch.load(std::memory_order_acquire) || !store) {
        prepare_compute_once(dev, entry);
        return;
    }

    const void* ptr = entry.deferred_bytecode.empty() ? nullptr : entry.deferred_bytecode.data();
    const uint64_t sz = entry.deferred_bytecode.empty() ? entry.cs_size : uint64_t(entry.deferred_bytecode.size());
    std::chrono::steady_clock::duration t_driver{};
    ComputeBuildOutcome out =
        compile_or_restore_compute(dev, entry.program_hash, ptr, sz, entry.identity, {}, true, t_driver);
    if (!out.pipeline) {
        // Defer translator refusals to first dispatch (never fail boot over a compute shader that is never dispatched).
        std::call_once(entry.built, [&] { publish_compute_outcome_locked(dev, entry, out); });
        return;
    }

    const uint64_t single_cap = g_single_bg_resident_cap.load(std::memory_order_relaxed);
    const uint64_t total_cap = g_total_bg_resident_cap.load(std::memory_order_relaxed);
    const uint64_t cur_non_manifest_resident =
        dev->gpl_cache ? dev->gpl_cache->compute_bg_non_manifest_resident_bytes.load(std::memory_order_relaxed) : 0ull;
    const bool release_for_lazy_restore =
        out.persisted && !entry.in_compute_manifest && !entry.urgent_dispatch.load(std::memory_order_acquire) &&
        (out.resident_bytes > single_cap || cur_non_manifest_resident + out.resident_bytes > total_cap);
    if (release_for_lazy_restore) {
        vkDestroyPipeline(dev->ctx->device(), out.pipeline, nullptr);
        entry.store_compiled.store(true, std::memory_order_release);
        return;
    }

    // Keep manifest programs and small/urgent non-manifest pipelines resident directly (zero first-dispatch restore).
    bool adopted = false;
    const uint64_t adopted_bytes = out.resident_bytes;
    std::call_once(entry.built, [&] {
        adopted = true;
        publish_compute_outcome_locked(dev, entry, out);
    });
    if (adopted && !entry.in_compute_manifest && dev->gpl_cache)
        dev->gpl_cache->compute_bg_non_manifest_resident_bytes.fetch_add(adopted_bytes, std::memory_order_relaxed);
    if (!adopted && out.pipeline)
        vkDestroyPipeline(dev->ctx->device(), out.pipeline, nullptr);
}

} // namespace

void enqueue_compute_prepare(XsDevice* dev, std::shared_ptr<PipelineEntry> entry) {
    if (!dev || !dev->gpl_cache || !entry)
        return;
    GplCache& gpl = *dev->gpl_cache;
    const PipelineJobKey jkey{entry->cs_store_key.lo, entry->cs_store_key.hi, PipelineJobKind::ComputeCompile};
    const uint64_t tag = entry->program_hash;
    std::string label = entry->identity;
    const PipelineSubmitResult res = gpl.scheduler.submit(
        jkey, PipelineJobPriority::Session,
        [dev, entry = std::move(entry)]() -> PipelineJobOutcome {
            compile_compute_background(dev, *entry);
            return PipelineJobOutcome::Done;
        },
        tag, std::move(label));
    if (res == PipelineSubmitResult::Enqueued)
        gpl.compute_prepare_enqueued.fetch_add(1, std::memory_order_relaxed);
}

// Device slot 62 (areas/design/pipeline-miss.md §3.4): return a valid non-null XsPipelineState* in microseconds.
// Pre-warmed entries claim immediately; cached warm entries stay lazy (restored in <1 ms on first dispatch to save
// driver memory); cold misses capture immediately and start preparing on background workers (P2) so a first-seen
// shader never stalls Close or vanishes if killed mid-compile.
std::shared_ptr<PipelineEntry> create_lazy_compute(XsDevice* dev, const ComputePipelineDesc& desc, uint64_t rip) {
    const uint32_t key = root_key_of(desc.raw_root_signature);
    char root[32];
    std::snprintf(root, sizeof root, " root key 0x%x", key);
    auto entry = find_or_add(dev, hash_compute_pipeline_desc(desc) ^ (uint64_t(key) * 0x9E3779B97F4A7C15ull), true,
                             program_identity("CS", desc.cs) + root);
    std::call_once(entry->init_once, [&] {
        entry->program_hash = desc.cs.hash_fnv1a;
        entry->stage_hash[0] = desc.cs.hash_fnv1a;
        entry->cs_size = desc.cs.size_bytes;
        entry->cs_store_key = store_key_compute(desc.cs.hash_fnv1a, desc.cs.size_bytes);
        entry->identity = program_identity("CS", desc.cs);
        entry->create_rip = rip;
        if (dev->ctx) {
            if (const auto* fam = dev->ctx->config().diag.find_shader_batched_family(desc.cs.hash_fnv1a)) {
                entry->batched_family_id = fam->family_id;
                entry->batched_variant_id = fam->variant_id;
                entry->batched_flags = fam->flags;
            }
        }
        if (dev->ctx->instance_compute_runs_enabled() && dev->gpl_cache && desc.cs.guest_ptr && desc.cs.size_bytes > 0)
            entry->batched_cs_bytes = retain_ps_bytecode(*dev->gpl_cache, desc.cs);
        if (RootLayout own;
            desc.cs.guest_ptr && decode_translated_root_signature_blob(desc.cs.guest_ptr, desc.cs.size_bytes, own)) {
            entry->uav_slots = filter_stage_table_uav_slots(own, desc.cs.guest_ptr, desc.cs.size_bytes, 0u,
                                                            entry->uav_has_unbounded, &entry->table_uav_unbounded);
            entry->own_directly_indexed = (own.flags & kRootHeapDirectlyIndexed) != 0;
            if (entry->own_directly_indexed) {
                FssmDirectHeapAccess dha{};
                (void)decode_fssm_direct_heap_access(desc.cs.guest_ptr, desc.cs.size_bytes, 0u, dha);
                entry->direct_heap_access = dha;
                entry->direct_uav_image_possible = !dha.known || dha.uav_image;
            } else {
                entry->direct_heap_access = FssmDirectHeapAccess{true, false, false, false, false};
            }
            entry->own_root_layout = std::make_shared<const RootLayout>(std::move(own));
        }
        if (desc.cs.guest_ptr && desc.cs.size_bytes > 0) {
            ShaderUsedTableSlots used;
            if (decode_shader_used_table_slots(desc.cs.guest_ptr, desc.cs.size_bytes, 0u, used))
                entry->used_table_slots = std::make_shared<const ShaderUsedTableSlots>(std::move(used));
            bool fssm_uses_images = true;
            if (decode_cs_uses_images(desc.cs.guest_ptr, desc.cs.size_bytes, 0u, fssm_uses_images))
                entry->image_use.store(fssm_uses_images ? PipelineImageUse::UsesImages : PipelineImageUse::NoImages,
                                       std::memory_order_release);
        }
        if (__builtin_expect(dev->ctx && dev->ctx->frame_capture().config().dispatch_packet, 0) && desc.cs.guest_ptr &&
            desc.cs.size_bytes > 0) {
            dev->ctx->frame_capture().remember_compute_program(desc.cs.hash_fnv1a, desc.cs.guest_ptr, desc.cs.size_bytes);
            const auto& fc_cfg = dev->ctx->frame_capture().config();
            if ((entry->own_directly_indexed || (key & kRootHeapDirectlyIndexed)) &&
                (!fc_cfg.has_focus_shader() || fc_cfg.matches_focus_hash(entry->hash) ||
                 fc_cfg.matches_focus_hash(entry->program_hash))) {
                entry->heap_trace = std::make_unique<PipelineEntry::HeapTracePipeline>();
                entry->heap_trace->bytecode = retain_ps_bytecode(*dev->gpl_cache, desc.cs);
            }
        }
        if (__builtin_expect(census::enabled(), 0) && desc.cs.guest_ptr && desc.cs.size_bytes > 0 && !entry->census) {
            // gate 67: its bytes kept; its census variant is built once it is dispatched in the census lead-in
            entry->census = std::make_unique<PipelineEntry::HeapTracePipeline>();
            entry->census->bytecode = retain_ps_bytecode(*dev->gpl_cache, desc.cs);
        }
        if (__builtin_expect(rt_registry().checking_enabled(), 0) && desc.cs.guest_ptr && desc.cs.size_bytes > 0) {
            const RtPoolCheckingStage st{desc.cs.guest_ptr, desc.cs.size_bytes, 0u, entry->own_root_layout.get()};
            rt_pool_checking_register_pipeline_stages(entry.get(), std::span(&st, 1));
        }
        if (desc.raw_root_signature && desc.cs.guest_ptr && desc.cs.size_bytes > 0 &&
            !runtime_config().pipeline_capture_path.empty()) {
            const auto* rs = static_cast<XsRootSignature*>(desc.raw_root_signature);
            capture_compute_pipeline(desc, rs->blob, rs->blob_hash);
        }

        // If the startup manifest pre-warmer already restored this compute pipeline, claim it immediately
        // (unless --pass-over-programs explicitly refuses this program hash).
        GplCache::PrewarmedCompute pw{};
        if (!__builtin_expect(is_program_passed_over(desc.cs.hash_fnv1a), 0) &&
            try_claim_prewarmed(dev, entry->cs_store_key, pw, false)) {
            remember_fault_program(pw.program_id, entry->program_hash);
            entry->pipeline = pw.pipeline;
            std::copy(pw.console_group, pw.console_group + 3, entry->console_group);
            entry->root_key = pw.root_key;
            entry->launch = pw.launch;
            entry->native_abi = pw.native_abi;
            entry->reads_thread_counts = pw.reads_thread_counts;
            entry->has_global_store = pw.has_global_store;
            entry->all_addrs_from_desc.store(pw.all_addresses_from_descriptors, std::memory_order_release);
            entry->wave_groups = pw.wave_groups;
            entry->resident_bytes = pw.resident_bytes;
            if (!pw.declared_buffer_slots.empty())
                dev->ctx->set_pipeline_native_buffer_slots(entry.get(), pw.declared_buffer_slots);
            entry->rt_use.store(pw.rt_use, std::memory_order_release);
            if (pw.image_use != PipelineImageUse::Unknown)
                entry->image_use.store(pw.image_use, std::memory_order_release);
            ++dev->pipelines_built;
            ++dev->gpl_cache->compute_resident;
            dev->gpl_cache->compute_resident_bytes.fetch_add(pw.resident_bytes, std::memory_order_relaxed);
            if (__builtin_expect(pgo_specialize_enabled(), 0))
                pgo_register_compute_pso(dev, entry.get(), desc.cs.hash_fnv1a, desc.cs.guest_ptr, desc.cs.size_bytes,
                                         entry->identity, pw.pgo_recipe, pw.pgo_known,
                                         compute_aliases(entry->cs_store_key, desc.cs.hash_fnv1a).active);
            entry->ready.store(true, std::memory_order_release);
            return;
        }

        ++dev->gpl_cache->compute_deferred;
        if (desc.cs.guest_ptr && desc.cs.size_bytes > 0) {
            const auto* bytes = static_cast<const uint8_t*>(desc.cs.guest_ptr);
            entry->deferred_bytecode.assign(bytes, bytes + desc.cs.size_bytes);
        }
        const StoreKey cs_akey = compute_aliases(entry->cs_store_key, desc.cs.hash_fnv1a).active;
        if (__builtin_expect(pgo_specialize_enabled(), 0))
            pgo_register_compute_pso(dev, entry.get(), desc.cs.hash_fnv1a, desc.cs.guest_ptr, desc.cs.size_bytes,
                                     entry->identity, {}, false, cs_akey);
        PipelineBinaryStore* store = dev->ctx->binary_store();
        const bool cold_miss = store ? !store->contains_alias(cs_akey) : !pipeline_cache_path().empty();
        bool should_bg_prep = cold_miss && !__builtin_expect(is_program_passed_over(desc.cs.hash_fnv1a), 0);
        // When compute_used.bin already seeded the used compute set, skip eagerly background-compiling cold compute
        // shaders outside that manifest (matching gfx_deferred): prevents 400% CPU / libnvidia-gpucomp lock churn
        // compiling ~550 never-dispatched shaders on every warm launch, while keeping manifest shaders resident.
        if (dev->gpl_cache) {
            std::lock_guard<std::mutex> mlk(dev->gpl_cache->manifest_mu);
            if (dev->gpl_cache->compute_manifest_seeded) {
                const bool in_manifest =
                    dev->gpl_cache->manifest_keys.find(entry->cs_store_key) != dev->gpl_cache->manifest_keys.end();
                entry->in_compute_manifest = in_manifest;
                if (!in_manifest)
                    should_bg_prep = false;
            }
        }
        // The boot drain waits for every queued compute job, even if the title
        // never dispatches that shader. In lazy mode materialize_compute builds
        // from the retained bytes on first dispatch. Offline Prepare is separate.
        if (dev->ctx->config().perf.defer_cold_compute(!entry->deferred_bytecode.empty()))
            should_bg_prep = false;
        if (should_bg_prep)
            enqueue_compute_prepare(dev, entry);
    });
    return entry;
}

void materialize_compute(XsDevice* dev, std::shared_ptr<PipelineEntry> entry_ptr) {
    if (!entry_ptr)
        return;
    PipelineEntry& entry = *entry_ptr;
    if (__builtin_expect(!entry.ready.load(std::memory_order_acquire), 0)) {
        const auto t0 = std::chrono::steady_clock::now();
        const GuestThread::WaitScope note("building a compute pipeline or waiting for it (the object is its CS)",
                                          entry.program_hash, diag::tl::Bucket::compile);
        entry.urgent_dispatch.store(true, std::memory_order_release);
        bool stolen = false;
        bool promoted = false;
        PipelineBinaryStore* store = (dev && dev->ctx) ? dev->ctx->binary_store() : nullptr;
        const StoreKey cs_akey = compute_aliases(entry.cs_store_key, entry.program_hash).active;
        const bool after_boot =
            dev && dev->gpl_cache && dev->gpl_cache->boot_drain_done.load(std::memory_order_acquire);
        const bool is_cold_compile =
            !entry.store_compiled.load(std::memory_order_acquire) && !(store && store->contains_alias(cs_akey));
        const char* action = is_cold_compile ? "inline" : "restore";
        const PipelineJobKey jkey{entry.cs_store_key.lo, entry.cs_store_key.hi, PipelineJobKind::ComputeCompile};

        struct StolenGuard {
            PipelineScheduler* sched = nullptr;
            PipelineJobKey key{};
            PipelineEntry* ent = nullptr;
            ~StolenGuard() {
                if (sched) {
                    const PipelineJobOutcome out =
                        (ent && ent->pipeline) ? PipelineJobOutcome::Done : PipelineJobOutcome::Retryable;
                    sched->finish_stolen(key, out);
                }
            }
        } stolen_guard{};

        if (dev && dev->gpl_cache) {
            GplCache& gpl = *dev->gpl_cache;
            const PipelinePromoteResult pr = gpl.scheduler.promote_or_steal(jkey);
            if (pr == PipelinePromoteResult::Promoted) {
                promoted = true;
                action = "promoted";
                gpl.scheduler.wait_key(jkey);
            } else if (pr == PipelinePromoteResult::InFlight) {
                action = "in_flight";
                gpl.scheduler.wait_key(jkey);
            } else if (pr == PipelinePromoteResult::Stolen) {
                stolen = true;
                action = "stolen";
                stolen_guard = {&gpl.scheduler, jkey, &entry};
            }
        }
        if (!entry.ready.load(std::memory_order_acquire))
            prepare_compute_once(dev, entry);
        const uint64_t dur_ns = uint64_t(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
        const uint64_t dur_us = dur_ns / 1000;
        if (after_boot && dev && dev->gpl_cache) {
            // Count every post-boot recording-thread compute compile OR restore in one counter/event so zero means
            // zero hitches of either kind.
            dev->gpl_cache->compute_cold_dispatches.fetch_add(1, std::memory_order_relaxed);
            char qid[256];
            DIAG(gfx_compute_cold_dispatch, "kind=%s hash=0x%016llx id=%s action=%s dur_us=%llu",
                 is_cold_compile ? "compile" : "restore", static_cast<unsigned long long>(entry.program_hash),
                 diag::quote(qid, sizeof qid, entry.identity.c_str()), action, static_cast<unsigned long long>(dur_us));
        }
        if (dev && dev->gpl_cache) {
            dev->gpl_cache->frame_restores.fetch_add(1, std::memory_order_relaxed);
            dev->gpl_cache->frame_restore_us.fetch_add(dur_us, std::memory_order_relaxed);
            dev->gpl_cache->total_restore_us.fetch_add(dur_us, std::memory_order_relaxed);
        }
        if (dev && dev->ctx && dev->ctx->stutter_log_active() && dur_ns >= dev->ctx->stutter_threshold_ns()) {
            char detail[256];
            std::snprintf(detail, sizeof detail, "stage=compute kind=%s stolen=%u promoted=%u hash=0x%016llx id=%.160s",
                          is_cold_compile ? "compile" : "restore", unsigned(stolen), unsigned(promoted),
                          static_cast<unsigned long long>(entry.program_hash), entry.identity.c_str());
            dev->ctx->log_stutter_event("PIPELINE", dur_ns, detail);
        }
    }
    if (!entry.pipeline)
        refused_at_creation(entry, entry.create_rip);
}

void maybe_switch_scheduler_to_play_on_present(XsDevice* dev) noexcept {
    if (!dev || !dev->gpl_cache)
        return;
    GplCache& gpl = *dev->gpl_cache;
    if (__builtin_expect(gpl.boot_drain_done.load(std::memory_order_acquire), 1))
        return;
    const bool hook_armed = g_boot_drain_hook_armed.load(std::memory_order_acquire);
    // Unpatched / synthetic runs switch on the very first present; patched game runs keep the wide Boot budget while
    // splash presents run (g_phase_ok == 2) and fall back to Play on the first main-driven present (g_phase_ok == 1)
    // if the boot shader-group drain hook never fired.
    if (hook_armed && diag::phases::stats().ok == 0)
        return;
    (void)gpl.scheduler.wait_kind_for(PipelineJobKind::UtilityPrebuild, std::chrono::milliseconds(5000));
    prebuild_device_utility_pipelines(dev->ctx);
    if (gpl.boot_drain_done.exchange(true, std::memory_order_acq_rel))
        return;
    const PipelineSchedulerStats before = gpl.scheduler.stats();
    gpl.scheduler.set_phase(PipelineSchedulerPhase::Play);
    const PipelineSchedulerStats after = gpl.scheduler.stats();
    const uint64_t frame = dev->ctx ? dev->ctx->frame_number() : 0ull;
    DIAG(gfx_boot_play_fallback, "reason=%s frame=%llu boot_workers=%zu play_workers=%zu",
         hook_armed ? "first_main_present_hook_missed" : "first_present_no_hook",
         static_cast<unsigned long long>(frame), before.boot_budget, after.play_budget);
}

void prebuild_device_utility_pipelines(VkDeviceContext* ctx) {
    if (!ctx)
        return;
    ctx->prebuild_utility_pipelines();
    prebuild_twin_convert_pipelines(*ctx);
}

} // namespace pipeline_detail

using namespace pipeline_detail;

void compute_pipeline_store_key(uint64_t program_hash, uint64_t program_size, uint64_t& lo, uint64_t& hi) noexcept {
    const StoreKey k = store_key_compute(program_hash, program_size);
    lo = k.lo;
    hi = k.hi;
}
void compute_pipeline_batched_store_key(uint64_t program_hash, uint64_t program_size, uint64_t& lo,
                                        uint64_t& hi) noexcept {
    const StoreKey k = store_key_compute_batched(program_hash, program_size);
    lo = k.lo;
    hi = k.hi;
}

void set_boot_pipeline_drain_hook_armed(bool armed) noexcept {
    g_boot_drain_hook_armed.store(armed, std::memory_order_release);
}

bool boot_pipeline_drain_hook_armed() noexcept {
    return g_boot_drain_hook_armed.load(std::memory_order_acquire);
}

BootComputeDrainResult drain_boot_compute_pipelines(void* com_device, uint64_t no_progress_timeout_ms,
                                                    bool emit_failure_event) {
    BootComputeDrainResult out{};
    auto* dev = com_device ? static_cast<XsDevice*>(com_device) : active_com_device();
    if (!dev) {
        out.ok = false;
        out.why = "no active graphics device during boot compute drain";
        if (emit_failure_event) {
            char qwhy[256];
            DIAG(gfx_boot_compute_drain_failed,
                 "reason=no_device outstanding=0 in_flight=0 queued=0 failed=0 elapsed_ms=0 first_hash=0x0 "
                 "first_id=\"\" why=%s",
                 diag::quote(qwhy, sizeof qwhy, out.why.c_str()));
        }
        return out;
    }
    GplCache& gpl = ensure_gpl_cache(dev);
    const auto t0 = std::chrono::steady_clock::now();
    DIAG_ALWAYS(gfx_boot_compute_drain, "stage=begin lazy=%d", int(dev->ctx && dev->ctx->config().perf.profile_lazy));
    const PipelineDrainResult dr =
        gpl.scheduler.wait_kind_for(PipelineJobKind::ComputeCompile, std::chrono::milliseconds(no_progress_timeout_ms));
    const uint64_t elapsed_ms =
        uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count());
    out.compiled = dr.completed_count;
    out.elapsed_ms = elapsed_ms;
    out.in_flight = dr.in_flight;
    out.queued = dr.queued;
    out.outstanding = dr.outstanding.size();
    out.failed = dr.failures.size();

    if (!dr.completed) {
        out.ok = false;
        out.timed_out = dr.timed_out;
        if (!dr.outstanding.empty()) {
            out.first_hash = dr.outstanding[0].tag;
            out.first_id = dr.outstanding[0].label;
        }
        out.why = dr.timed_out ? "no progress waiting for boot compute compiles"
                               : "pipeline scheduler stopped before boot compute compiles finished";
        if (emit_failure_event) {
            char qid[256], qwhy[256];
            DIAG(gfx_boot_compute_drain_failed,
                 "reason=%s outstanding=%zu in_flight=%zu queued=%zu failed=%zu elapsed_ms=%llu first_hash=0x%016llx "
                 "first_id=%s why=%s",
                 dr.timed_out ? "timeout" : "stopped", out.outstanding, out.in_flight, out.queued, out.failed,
                 static_cast<unsigned long long>(out.elapsed_ms), static_cast<unsigned long long>(out.first_hash),
                 diag::quote(qid, sizeof qid, out.first_id.c_str()), diag::quote(qwhy, sizeof qwhy, out.why.c_str()));
        }
        return out;
    }

    if (!dr.failures.empty() && !runtime_config().continue_past_refused) {
        out.ok = false;
        out.first_hash = dr.failures[0].tag;
        out.first_id = dr.failures[0].label;
        out.why = dr.failures[0].why;
        if (emit_failure_event) {
            char qid[256], qwhy[256];
            DIAG(gfx_boot_compute_drain_failed,
                 "reason=compile_failed outstanding=0 in_flight=0 queued=0 failed=%zu elapsed_ms=%llu "
                 "first_hash=0x%016llx first_id=%s why=%s",
                 out.failed, static_cast<unsigned long long>(out.elapsed_ms),
                 static_cast<unsigned long long>(out.first_hash), diag::quote(qid, sizeof qid, out.first_id.c_str()),
                 diag::quote(qwhy, sizeof qwhy, out.why.c_str()));
        }
        return out;
    }

    if (!gpl.boot_drain_done.load(std::memory_order_acquire)) {
        // Drain ALL boot-submitted graphics library/link/prewarm jobs together until simultaneously idle (so a
        // GfxLink job enqueueing a GfxPrLib upgrade cannot escape the drain) BEFORE publishing boot_drain_done and
        // narrowing from Boot to Play budget (S8).
        const PipelineDrainResult gdr = gpl.scheduler.wait_kinds_for(
            {PipelineJobKind::PrewarmPr, PipelineJobKind::PrewarmFs, PipelineJobKind::GfxFsLib,
             PipelineJobKind::GfxPrLib, PipelineJobKind::GfxLink, PipelineJobKind::UtilityPrebuild},
            std::chrono::milliseconds(no_progress_timeout_ms));
        out.elapsed_ms = uint64_t(
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count());
        if (!gdr.completed) {
            out.ok = false;
            out.timed_out = gdr.timed_out;
            out.in_flight = gdr.in_flight;
            out.queued = gdr.queued;
            out.outstanding = gdr.outstanding.size();
            out.failed = gdr.failures.size();
            if (!gdr.outstanding.empty()) {
                out.first_hash = gdr.outstanding[0].tag;
                out.first_id = gdr.outstanding[0].label;
            }
            out.why = gdr.timed_out ? "no progress waiting for boot graphics pipeline jobs"
                                    : "pipeline scheduler stopped before boot graphics pipeline jobs finished";
            if (emit_failure_event) {
                char qid[256], qwhy[256];
                DIAG(gfx_boot_compute_drain_failed,
                     "reason=%s outstanding=%zu in_flight=%zu queued=%zu failed=%zu elapsed_ms=%llu "
                     "first_hash=0x%016llx first_id=%s why=%s",
                     gdr.timed_out ? "timeout" : "stopped", out.outstanding, out.in_flight, out.queued, out.failed,
                     static_cast<unsigned long long>(out.elapsed_ms), static_cast<unsigned long long>(out.first_hash),
                     diag::quote(qid, sizeof qid, out.first_id.c_str()),
                     diag::quote(qwhy, sizeof qwhy, out.why.c_str()));
            }
            return out;
        }
        if (!gdr.failures.empty() && !runtime_config().continue_past_refused) {
            out.ok = false;
            out.failed = gdr.failures.size();
            out.first_hash = gdr.failures[0].tag;
            out.first_id = gdr.failures[0].label;
            out.why = gdr.failures[0].why;
            if (emit_failure_event) {
                char qid[256], qwhy[256];
                DIAG(gfx_boot_compute_drain_failed,
                     "reason=compile_failed outstanding=0 in_flight=0 queued=0 failed=%zu elapsed_ms=%llu "
                     "first_hash=0x%016llx first_id=%s why=%s",
                     out.failed, static_cast<unsigned long long>(out.elapsed_ms),
                     static_cast<unsigned long long>(out.first_hash),
                     diag::quote(qid, sizeof qid, out.first_id.c_str()),
                     diag::quote(qwhy, sizeof qwhy, out.why.c_str()));
            }
            return out;
        }
        prebuild_device_utility_pipelines(dev->ctx);
        out.elapsed_ms = uint64_t(
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count());
        if (!gpl.boot_drain_done.exchange(true, std::memory_order_acq_rel)) {
            const PipelineSchedulerStats before = gpl.scheduler.stats();
            gpl.scheduler.set_phase(PipelineSchedulerPhase::Play);
            const PipelineSchedulerStats after = gpl.scheduler.stats();
            DIAG_ALWAYS(gfx_boot_compute_drain,
                        "stage=complete compiled=%zu elapsed_ms=%llu boot_workers=%zu play_workers=%zu", out.compiled,
                        static_cast<unsigned long long>(out.elapsed_ms), before.boot_budget, after.play_budget);
        }
    }
    prebuild_device_utility_pipelines(dev->ctx);
    out.ok = true;
    return out;
}

uint32_t device_compute_cold_dispatches(void* com_device) noexcept {
    const auto* dev = com_device ? static_cast<const XsDevice*>(com_device) : active_com_device();
    if (!dev || !dev->gpl_cache)
        return 0;
    return dev->gpl_cache->compute_cold_dispatches.load(std::memory_order_relaxed);
}

void set_compute_bg_resident_budget_for_test(uint64_t single_bytes, uint64_t total_bytes) noexcept {
    g_single_bg_resident_cap.store(single_bytes ? single_bytes : kDefaultSingleBgResidentBytes,
                                   std::memory_order_relaxed);
    g_total_bg_resident_cap.store(total_bytes ? total_bytes : kDefaultTotalBgResidentBytes, std::memory_order_relaxed);
}

} // namespace host::gfx
