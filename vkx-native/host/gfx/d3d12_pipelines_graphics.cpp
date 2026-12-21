#include "gfx/d3d12_pipelines_internal.h"
#include "gfx/rt_registry.h"

#include <xlat/heap_trace.h>

#include <sstream>
#include <chrono>
#include <algorithm>
#include <cstdlib>
#include <thread>
#include "gfx/vk_census.h"
#include "gfx/ab_toggle.h"
#include "xlat/heap_trace.h"
#include <condition_variable>
#include <deque>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace host::gfx {

std::shared_ptr<const GraphicsPacketPipeline> pipeline_graphics_packet(const void* com_pso) {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    return p && p->entry ? p->entry->graphics_packet : nullptr;
}

} // namespace host::gfx

namespace host::gfx::pipeline_detail {

// Compiles or restores a monolithic descriptor-heap graphics pipeline (used when `stage_is_overridden(desc)` is true
// so the driver performs full cross-stage dead-output/arithmetic pruning across MS/VS and PS), persisting the driver
// binary and `MonoGfxSidecar` in `PipelineBinaryStore` keyed by both per-stage-digest aliases and full content key.
MonoGraphicsOutcome build_or_restore_mono_graphics(XsDevice* dev, PipelineEntry& entry,
                                                   const GraphicsPipelineDesc& desc, uint64_t desc_hash,
                                                   uint32_t root_key, bool mesh, bool rect,
                                                   VkPrimitiveTopology vi_topology, std::string_view compile_name,
                                                   bool is_deferred, GraphicsBuildTiming& timing) {
    MonoGraphicsOutcome out{};
    auto refuse = [&](const std::string& why) -> MonoGraphicsOutcome {
        entry.refusal = "graphics pipeline (device slot 86) for " + entry.identity + ": " + why;
        return out;
    };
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
    for (const Named& n : order) {
        if (n.ref->present() && __builtin_expect(is_program_passed_over(n.ref->hash_fnv1a), 0))
            return refuse(std::string("no translated GPU program for ") + program_identity(n.name, *n.ref) + ": " +
                          kPassOverRefusalMessage);
    }

    PipelineBinaryStore* store = dev->ctx->binary_store();
    const StoreKey skey = store ? store_key_mono_gfx(desc, desc_hash, root_key, dev->ctx->depth_clip_enable_enabled(),
                                                     dev->ctx->eds3_fo_mask())
                                : StoreKey{};
    const bool alias_allowed = store != nullptr && mono_gfx_can_use_alias(desc);
    const PipelineAliases aliases = alias_allowed ? mono_gfx_aliases(desc, skey, dev->ctx->vrs()) : PipelineAliases{};
    const std::string_view cname = compile_name.empty() ? std::string_view(entry.identity) : compile_name;

    auto try_restore_from_sidecar = [&](const MonoGfxSidecar& sc, const std::vector<PipelineBinaryBlob>& blobs,
                                        std::string& fail_why) -> bool {
        if (!reinstall_literal_samplers(dev, sc.samplers)) {
            fail_why = "literal sampler index mismatch";
            return false;
        }
        guard_sw_bvh_fallback_under_elision(dev->ctx, sc.sw_bvh_fallback, entry.stage_hash[0],
                                            sc.stages.empty() ? 0u : sc.stages[0].program_id, "MONO_GFX");
        HeapGraphicsPipeline rp{};
        rp.mesh = mesh;
        rp.desc = &desc;
        rp.topology = vi_topology;
        rp.stage_count = uint32_t(sc.stages.size());
        for (uint32_t i = 0; i < rp.stage_count; ++i) {
            const MonoGfxStageSidecar& st = sc.stages[i];
            rp.stages[i] = {st.stage,    nullptr, &st.specialisation, st.full_subgroups, st.required_subgroup_size,
                            st.native_v1};
        }
        uint32_t vertex_bindings = 0;
        if (!mesh) {
            std::string vwhy;
            vertex_input_for(desc.input_elements, sc.vs_inputs, rp.bindings, rp.attributes, vertex_bindings, vwhy);
            if (!vwhy.empty()) {
                fail_why = vwhy;
                return false;
            }
        }
        const auto t_d0 = std::chrono::steady_clock::now();
        ScopedVkPipeline restored{dev->ctx->device(), dev->ctx->restore_heap_graphics_pipeline(rp, blobs, fail_why)};
        timing.driver += std::chrono::steady_clock::now() - t_d0;
        if (!restored.handle)
            return false;
        for (const auto& st : sc.stages)
            remember_fault_program(st.program_id, st.program_hash);
        entry.root_key = sc.root_key;
        entry.vertex_bindings = vertex_bindings;
        if (!sc.declared_buffer_slots.empty())
            dev->ctx->set_pipeline_native_buffer_slots(&entry, sc.declared_buffer_slots);
        entry.rt_use.store(sc.rt_use, std::memory_order_release);
        entry.pipeline = restored.release();
        ++dev->pipelines_built;
        if (dev->gpl_cache)
            ++dev->gpl_cache->binary_hits;
        if (__builtin_expect(pgo_specialize_enabled() && desc.ps.present() && sc.has_ps_pgo_recipe, 0))
            pgo_register_graphics_non_gpl_pso(dev, &entry, desc, mesh, rect, sc.ps_pgo_recipe);
        return true;
    };

    bool alias_failed = false;
    if (alias_allowed) {
        StoreKey ckey{};
        if (aliases.warm(*store, &ckey)) {
            std::vector<uint8_t> sc_bytes;
            std::vector<PipelineBinaryBlob> blobs;
            MonoGfxSidecar sc;
            std::string fail_why;
            if (!store->lookup(ckey, sc_bytes, blobs)) {
                fail_why = "dangling or corrupt content record for alias";
            } else if (!decode_mono_gfx_sidecar(sc_bytes, sc)) {
                fail_why = "sidecar decode failed";
            } else if (try_restore_from_sidecar(sc, blobs, fail_why)) {
                out.ok = true;
                out.restored = true;
                out.in_cache = true;
                out.persisted = true;
                entry.prebuild_ok = true;
                return out;
            }
            alias_failed = true;
            if (is_deferred && dev->gpl_cache)
                ++dev->gpl_cache->lazy_store_misses;
            record_restore_failure(dev, "MONO GFX", entry.identity, fail_why);
        }
    }

    std::vector<RecordedLiteralSampler> recorded_samplers;
    TranslationContext tc = make_translation_context(dev, store ? &recorded_samplers : nullptr);
    ProgramTranslation t[5];
    HeapGraphicsPipeline p{};
    p.mesh = mesh;
    p.desc = &desc;
    p.topology = vi_topology;
    MonoGfxSidecar sc_out{};
    PipelineRtUse gfx_rt_use = PipelineRtUse::NoRt;
    for (int i = 0; i < 5; ++i) {
        const Named& n = order[i];
        if (!n.ref->present())
            continue;
        configure_stage_translation(tc, n.stage, vertex_translation_payload(mesh, desc.gs.present()), rect);
        tc.dual_src_blend = n.stage == ProgramStage::Pixel && blends_dual_source(desc);
        tc.full_precision_rt_mask = n.stage == ProgramStage::Pixel ? full_precision_rt_mask(desc) : uint8_t(0);
        const auto t_x0 = std::chrono::steady_clock::now();
        const bool found = find_translation(n.ref->hash_fnv1a, n.ref->guest_ptr, n.ref->size_bytes, tc, t[i]);
        timing.xlat += std::chrono::steady_clock::now() - t_x0;
        if (!found)
            return refuse(std::string("no translated GPU program for ") + program_identity(n.name, *n.ref) +
                          (t[i].refusal.empty() ? "" : ": " + t[i].refusal));
        if (t[i].stage != n.stage)
            return refuse(std::string("the translation of the ") + n.name + " is of another stage");
        if (static const bool sg = std::getenv("GFX_SPLIT_GEOMETRY") != nullptr; sg)
            program_write_note(n.ref->hash_fnv1a, t[i].spirv); // perf-frametime gate 61
        if (t[i].needs_uniform_control_flow && !dev->ctx->supports_uniform_control_flow())
            return refuse(std::string("the translation of the ") + n.name +
                          " needs VK_KHR_shader_subgroup_uniform_control_flow, which this device lacks");
        if (t[i].needs_image_int64_atomics && !dev->ctx->supports_image_int64_atomics())
            return refuse(std::string("the translation of the ") + n.name +
                          " needs 64-bit image atomics (shaderImageInt64Atomics), which this device lacks");
        if (t[i].launch != LaunchLayout::RootRegisters)
            return refuse(std::string("the translation of the ") + n.name +
                          " reads a root table (only the builder's compute programs do)");
        if (n.stage == ProgramStage::Mesh)
            if (const std::string why = mesh_limits_refusal(t[i], dev->ctx->mesh_limits()); !why.empty())
                return refuse(why);
        guard_sw_bvh_fallback_under_elision(dev->ctx, t[i].sw_bvh_fallback, n.ref->hash_fnv1a, t[i].program_id, n.name);
        sc_out.sw_bvh_fallback |= t[i].sw_bvh_fallback;
        merge_declared_buffer_slots(sc_out.declared_buffer_slots, t[i].declared_buffer_slots);
        gfx_rt_use = combine_pipeline_rt_use(gfx_rt_use, spirv_uses_ray_query(t[i].spirv));
        const bool full_sg = n.stage == ProgramStage::Mesh && t[i].full_subgroups;
        const uint32_t req_sg = graphics_required_subgroup(n.stage, t[i]);
        p.stages[p.stage_count++] = {n.vk, &t[i].spirv, &t[i].specialisation, full_sg, req_sg, t[i].native_abi};
        sc_out.stages.push_back(
            {n.vk, full_sg, req_sg, t[i].program_id, n.ref->hash_fnv1a, t[i].specialisation, t[i].native_abi});
        if (tc.rect_list_stage) {
            if (desc.gs.present() || desc.hs.present())
                return refuse("a rect list with its own geometry or tessellation stage");
            if (t[i].rect_stage.empty())
                return refuse("topology type 0x13 (rect list), and the vertex program's translation did not hand "
                              "back its rect-list stage");
            p.stages[p.stage_count++] = {
                VK_SHADER_STAGE_GEOMETRY_BIT, &t[i].rect_stage, nullptr, false, 0, t[i].native_abi};
            sc_out.stages.push_back({VK_SHADER_STAGE_GEOMETRY_BIT, false, 0, 0, 0, {}, t[i].native_abi});
            gfx_rt_use = combine_pipeline_rt_use(gfx_rt_use, spirv_uses_ray_query(t[i].rect_stage));
        }
    }
    uint32_t vertex_bindings = 0;
    if (!mesh) {
        std::string vwhy;
        vertex_input_for(desc.input_elements, t[0].inputs, p.bindings, p.attributes, vertex_bindings, vwhy);
        if (!vwhy.empty())
            return refuse(vwhy);
    }
    sc_out.root_key = t[0].root_key;
    sc_out.vs_inputs = t[0].inputs;
    sc_out.rt_use = gfx_rt_use;
    if (desc.ps.present()) {
        sc_out.ps_pgo_recipe = recipe_from_translation(t[4]);
        sc_out.has_ps_pgo_recipe = true;
    }
    if (runtime_config().time_pipelines) {
        for (uint32_t i = 0; i < p.stage_count; ++i) {
            if (const auto* c = p.stages[i].spirv)
                timing.code_hash = timing.code_hash * 31 + fnv1a(c->data(), c->size() * 4);
            if (const auto* sp = p.stages[i].specialisation)
                timing.spec_hash = timing.spec_hash * 31 + fnv1a(sp->data(), sp->size() * sizeof((*sp)[0]));
        }
    }

    StoreKey ckey{};
    std::optional<ContentBuild> build;
    bool replace = alias_failed;
    if (store) {
        ckey = content_key_mono_gfx(p, *dev->ctx, sc_out.root_key, sc_out.vs_inputs, recorded_samplers);
        if (dev->gpl_cache)
            build.emplace(*dev->gpl_cache, ckey);
        if (!alias_failed) {
            std::vector<uint8_t> sc_bytes;
            std::vector<PipelineBinaryBlob> blobs;
            MonoGfxSidecar sc;
            std::string fail_why;
            if (store->lookup(ckey, sc_bytes, blobs)) {
                if (!decode_mono_gfx_sidecar(sc_bytes, sc)) {
                    fail_why = "sidecar decode failed";
                } else if (try_restore_from_sidecar(sc, blobs, fail_why)) {
                    out.ok = true;
                    out.restored = true;
                    out.in_cache = true;
                    out.persisted = alias_allowed ? aliases.put(*store, ckey) : true;
                    entry.prebuild_ok = out.persisted;
                    return out;
                }
                replace = true;
                record_restore_failure(dev, "MONO GFX", entry.identity, fail_why);
            } else if (store->contains(ckey)) {
                replace = true;
                record_restore_failure(dev, "MONO GFX", entry.identity, "corrupt content record");
            }
        }
    }

    std::string cwhy;
    std::vector<PipelineBinaryBlob> captured;
    bool driver_in_cache = false;
    const auto t_d0 = std::chrono::steady_clock::now();
    ScopedVkPipeline compiled{dev->ctx->device(),
                              dev->ctx->create_heap_graphics_pipeline(
                                  p, cwhy, dev->vk_cache, runtime_config().time_pipelines ? &driver_in_cache : nullptr,
                                  cname, store ? &captured : nullptr)};
    timing.driver += std::chrono::steady_clock::now() - t_d0;
    if (!compiled.handle)
        return refuse(cwhy);

    for (const auto& st : sc_out.stages)
        remember_fault_program(st.program_id, st.program_hash);
    bool persisted = !store;
    if (store) {
        if (dev->gpl_cache)
            ++dev->gpl_cache->binary_misses;
        if (!captured.empty()) {
            sc_out.samplers = std::move(recorded_samplers);
            SidecarWriter sw;
            encode_mono_gfx_sidecar(sc_out, sw);
            if (store->put(ckey, sw.data(), sw.size(), captured, replace))
                persisted = alias_allowed ? aliases.put(*store, ckey) : true;
        }
    } else {
        const auto t_s0 = std::chrono::steady_clock::now();
        save_pipeline_cache_now_and_then(dev);
        timing.save += std::chrono::steady_clock::now() - t_s0;
    }

    entry.root_key = sc_out.root_key;
    entry.vertex_bindings = vertex_bindings;
    if (!sc_out.declared_buffer_slots.empty())
        dev->ctx->set_pipeline_native_buffer_slots(&entry, sc_out.declared_buffer_slots);
    entry.rt_use.store(sc_out.rt_use, std::memory_order_release);
    entry.pipeline = compiled.release();
    entry.prebuild_ok = persisted;
    ++dev->pipelines_built;
    if (__builtin_expect(pgo_specialize_enabled() && desc.ps.present() && sc_out.has_ps_pgo_recipe, 0))
        pgo_register_graphics_non_gpl_pso(dev, &entry, desc, mesh, rect, sc_out.ps_pgo_recipe);

    out.ok = true;
    out.restored = false;
    out.in_cache = driver_in_cache;
    out.persisted = persisted;
    return out;
}

// ---------------------------------------------------------------- program write facts: the background job (gate 61/62)
// (the table and the SPIR-V scan: vk_translate_split.cpp) For pipelines a warm load restores without translating:
// lazily. At creation a program whose write level is not known is parked (one copy of its bytes per program, at most
// 256 MiB in all; past that it stays unknown, a writer); only when a split window asks about it (program_write_level of
// an unknown program marks it wanted) does one low-priority thread translate it (no driver compile), learn its level and
// free its bytes. Programs no window asks about are never translated.
namespace {
struct ParkedProgram {
    XsDevice* dev = nullptr;
    ProgramStage stage;
    bool mesh = false, gs = false;
    std::vector<uint8_t> bytes;
};
struct WriteFactQueue {
    std::mutex mu;
    std::condition_variable cv;
    bool worker = false;
    std::unordered_map<uint64_t, ParkedProgram> parked;
    uint64_t bytes = 0, dropped = 0;
};
WriteFactQueue& wfq() {
    static WriteFactQueue* q = new WriteFactQueue();
    return *q;
}
bool split_geometry_on() {
    static const bool on = std::getenv("GFX_SPLIT_GEOMETRY") != nullptr;
    return on;
}
void write_fact_worker() {
    setpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)), 15);
    WriteFactQueue& q = wfq();
    std::vector<uint64_t> wanted;
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(q.mu);
            q.cv.wait_for(lk, std::chrono::milliseconds(200));
        }
        if (!program_write_take_wanted(wanted))
            continue;
        for (uint64_t h : wanted) {
            ParkedProgram p;
            {
                std::lock_guard<std::mutex> lk(q.mu);
                const auto it = q.parked.find(h);
                if (it == q.parked.end())
                    continue; // not parked (dropped): stays unknown
                p = std::move(it->second);
                q.bytes -= p.bytes.size();
                q.parked.erase(it);
            }
            TranslationContext tc = make_translation_context(p.dev);
            configure_stage_translation(tc, p.stage, vertex_translation_payload(p.mesh, p.gs), false);
            ProgramTranslation t;
            const bool ok = find_translation(h, p.bytes.data(), p.bytes.size(), tc, t);
            program_write_done(h, ok ? &t.spirv : nullptr, ok ? &t.rect_stage : nullptr);
        }
        std::lock_guard<std::mutex> lk(q.mu);
        program_write_queue_stats(q.parked.size(), q.dropped);
    }
}
// At a graphics pipeline's creation (every path): park its programs whose write level is not known yet.
void request_write_facts(XsDevice* dev, const GraphicsPipelineDesc& desc) {
    if (!split_geometry_on())
        return;
    const std::pair<const ShaderProgramRef*, ProgramStage> st[] = {
        {&desc.vs, ProgramStage::Vertex}, {&desc.hs, ProgramStage::Hull},     {&desc.ds, ProgramStage::Domain},
        {&desc.gs, ProgramStage::Geometry}, {&desc.ps, ProgramStage::Pixel}, {&desc.ms, ProgramStage::Mesh}};
    WriteFactQueue& q = wfq();
    std::lock_guard<std::mutex> lk(q.mu);
    bool any = false;
    for (const auto& [ref, stage] : st) {
        if (!ref->present() || q.parked.count(ref->hash_fnv1a))
            continue;
        if (q.bytes + ref->size_bytes > (256ull << 20)) { // bounded: past it the program stays unknown (a writer)
            ++q.dropped;
            continue;
        }
        if (!program_write_claim(ref->hash_fnv1a))
            continue; // known, or already parked
        ParkedProgram p;
        p.dev = dev;
        p.stage = stage;
        p.mesh = desc.ms.present();
        p.gs = desc.gs.present();
        const auto* b = static_cast<const uint8_t*>(ref->guest_ptr);
        p.bytes.assign(b, b + ref->size_bytes);
        q.bytes += ref->size_bytes;
        q.parked.emplace(ref->hash_fnv1a, std::move(p));
        any = true;
    }
    if (!any)
        return;
    program_write_queue_stats(q.parked.size(), q.dropped);
    if (!q.worker) {
        q.worker = true;
        std::thread(write_fact_worker).detach();
    }
}
} // namespace

// ---------------------------------------------------------------- split geometry twins (perf-frametime)
// GFX_SPLIT_GEOMETRY=<mesh program hash>[,<hash>...]: for a mesh pipeline of one of those programs, build in the
// background (1) phase 1, the mesh program as batched compute writing records (xlat Input::mesh_split = 1), and (2)
// the copy-mesh pipeline: the same fixed state and pixel program, the copy-mesh (mesh_split = 2) in the mesh stage.
// Both translations prune to the pixel program's input words, so their record layouts agree. Until both exist the
// draws stay whole (PipelineDrawInfo::split stays null).
namespace {
bool split_geometry_wants(uint64_t ms_hash) {
    static const std::vector<uint64_t> hashes = [] {
        std::vector<uint64_t> v;
        if (const char* e = std::getenv("GFX_SPLIT_GEOMETRY"))
            for (const char* q = e; *q;) {
                char* end = nullptr;
                const uint64_t h = std::strtoull(q, &end, 16);
                if (end == q)
                    break;
                if (h)
                    v.push_back(h);
                q = *end ? end + 1 : end;
            }
        return v;
    }();
    return std::find(hashes.begin(), hashes.end(), ms_hash) != hashes.end();
}

uint32_t split_auto_max_inflight() {
    static const uint32_t v = [] {
        const char* e = std::getenv("GFX_SPLIT_AUTO_MAX_INFLIGHT");
        const long n = e ? std::strtol(e, nullptr, 10) : 0;
        return n >= 1 && n <= 16 ? uint32_t(n) : 2u;
    }();
    return v;
}
bool split_auto_on() {
    static const bool on = [] {
        if (!std::getenv("GFX_SPLIT_GEOMETRY"))
            return false;
        const char* e = std::getenv("GFX_SPLIT_AUTO"); // gate 63: opt-in (=1); measured -0.017 ms as built
        return e && *e == '1';
    }();
    return on;
}
struct SplitAutoState;
SplitAutoState& sas();
void split_auto_verdict(uint64_t ms, uint64_t ps, bool ok, uint32_t inflight);
// ---- 5B stage 1 (perf-frametime gate 67): a split twin's native pixel pairing ----
// The game's native pack pixel shader (GFX_NATIVE_PS_DIR's override of this pixel program, `abi native-v1`) behind the
// lean copy-mesh (mesh_split 2: no fallback body, so it reads no root views and no descriptors), as one native-v1
// pipeline. Built only when provably safe; otherwise the twin keeps its translated pixel shader:
//   - the pixel override is native-v1 and declares no push word in bytes 64..79 (the copy-mesh's record pointers);
//   - the lean copy-mesh declares no descriptor binding and has the twin's record layout;
//   - every input component the native pixel shader reads is an output component of the copy-mesh.
namespace {
struct IfaceSlot {
    uint32_t loc, comp, width;
    bool per_prim;
};
// Locations / components / widths of a stage's Input or Output interface variables (storage 1 Input, 3 Output).
std::vector<IfaceSlot> spirv_interface(const std::vector<uint32_t>& w, uint32_t storage) {
    std::unordered_map<uint32_t, uint32_t> loc, comp, ptr_to, vec_n, arr_of;
    std::unordered_set<uint32_t> perprim;
    std::vector<std::pair<uint32_t, uint32_t>> vars; // (id, pointer type)
    for (size_t i = 5; i < w.size();) {
        const uint32_t op = w[i] & 0xffffu, n = w[i] >> 16;
        if (!n || i + n > w.size())
            break;
        if (op == 71 && n >= 4 && w[i + 2] == 30) // Location
            loc[w[i + 1]] = w[i + 3];
        if (op == 71 && n >= 4 && w[i + 2] == 31) // Component
            comp[w[i + 1]] = w[i + 3];
        if (op == 71 && n >= 3 && w[i + 2] == 5271) // PerPrimitiveEXT
            perprim.insert(w[i + 1]);
        if (op == 32 && n >= 4)
            ptr_to[w[i + 1]] = w[i + 3];
        if (op == 23 && n >= 4)
            vec_n[w[i + 1]] = w[i + 3];
        if ((op == 28 || op == 29) && n >= 3)
            arr_of[w[i + 1]] = w[i + 2];
        if (op == 59 && n >= 4 && w[i + 3] == storage)
            vars.push_back({w[i + 2], w[i + 1]});
        i += n;
    }
    std::vector<IfaceSlot> out;
    for (const auto& [id, pt] : vars) {
        const auto l = loc.find(id);
        if (l == loc.end())
            continue;
        uint32_t t = ptr_to.count(pt) ? ptr_to[pt] : 0;
        if (arr_of.count(t))
            t = arr_of[t]; // a mesh output array per vertex / primitive
        const uint32_t width = vec_n.count(t) ? vec_n[t] : 1u;
        out.push_back({l->second, comp.count(id) ? comp[id] : 0u, width, perprim.count(id) != 0});
    }
    return out;
}
// The instruction ranges [begin, end) of the functions reachable from the module's entry points (OpFunctionCall
// edges): a dead function (the copy-mesh's unused body) is never executed, so the guards below skip it.
std::vector<std::pair<size_t, size_t>> spirv_reachable_functions(const std::vector<uint32_t>& w) {
    std::unordered_map<uint32_t, std::pair<size_t, size_t>> range;
    std::unordered_map<uint32_t, std::vector<uint32_t>> calls;
    std::vector<uint32_t> entries;
    uint32_t cur = 0;
    size_t begin = 0;
    for (size_t i = 5; i < w.size();) {
        const uint32_t op = w[i] & 0xffffu, n = w[i] >> 16;
        if (!n || i + n > w.size())
            return {{5, w.size()}}; // malformed: scan everything
        if (op == 15 && n >= 3)
            entries.push_back(w[i + 2]);
        if (op == 54 && n >= 3) {
            cur = w[i + 2];
            begin = i;
        }
        if (op == 57 && n >= 4 && cur)
            calls[cur].push_back(w[i + 3]);
        if (op == 56 && cur) {
            range[cur] = {begin, i + n};
            cur = 0;
        }
        i += n;
    }
    std::vector<std::pair<size_t, size_t>> out;
    std::unordered_set<uint32_t> seen;
    while (!entries.empty()) {
        const uint32_t f = entries.back();
        entries.pop_back();
        if (!seen.insert(f).second)
            continue;
        if (const auto it = range.find(f); it != range.end())
            out.push_back(it->second);
        for (const uint32_t c : calls[f])
            entries.push_back(c);
    }
    return out;
}
// A descriptor-bound variable the module's code references (an operand inside a function), "" when none. A declared
// but unreferenced one is harmless; a referenced one may take its address from push data (the table blocks' mappings),
// which the native root arguments overwrite.
std::string spirv_referenced_binding(const std::vector<uint32_t>& w) {
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> bound; // id -> (set, binding)
    for (size_t i = 5; i < w.size();) {
        const uint32_t op = w[i] & 0xffffu, n = w[i] >> 16;
        if (!n || i + n > w.size())
            return "malformed module";
        if (op == 71 && n >= 4 && w[i + 2] == 34)
            bound[w[i + 1]].first = w[i + 3];
        if (op == 71 && n >= 4 && w[i + 2] == 33)
            bound[w[i + 1]].second = w[i + 3];
        i += n;
    }
    for (const auto& [b, e] : spirv_reachable_functions(w))
        for (size_t i = b; i < e;) {
            const uint32_t n = w[i] >> 16;
            if (!n)
                return "malformed module";
            for (uint32_t k = 1; k < n; ++k)
                if (const auto it = bound.find(w[i + k]); it != bound.end())
                    return "set " + std::to_string(it->second.first) + " binding " + std::to_string(it->second.second);
            i += n;
        }
    return {};
}
// Byte offsets of the push-constant members a module accesses (OpAccessChain / OpInBoundsAccessChain on a PushConstant
// variable with a constant first index); false when an access is not through a constant member index.
bool spirv_push_accesses(const std::vector<uint32_t>& w, std::vector<uint32_t>& offsets) {
    std::unordered_map<uint32_t, uint32_t> ptr_to, consts;
    std::unordered_map<uint64_t, uint32_t> member_off; // (struct << 32 | member) -> offset
    std::unordered_map<uint32_t, uint32_t> push_var_struct;
    for (size_t i = 5; i < w.size();) { // declarations
        const uint32_t op = w[i] & 0xffffu, n = w[i] >> 16;
        if (!n || i + n > w.size())
            return false;
        if (op == 72 && n >= 5 && w[i + 3] == 35)
            member_off[uint64_t(w[i + 1]) << 32 | w[i + 2]] = w[i + 4];
        if (op == 32 && n >= 4)
            ptr_to[w[i + 1]] = w[i + 3];
        if (op == 43 && n >= 4)
            consts[w[i + 2]] = w[i + 3];
        if (op == 59 && n >= 4 && w[i + 3] == 9)
            push_var_struct[w[i + 2]] = ptr_to.count(w[i + 1]) ? ptr_to[w[i + 1]] : 0u;
        i += n;
    }
    for (const auto& [fb, fe] : spirv_reachable_functions(w))
    for (size_t i = fb; i < fe;) { // accesses in reachable code only
        const uint32_t op = w[i] & 0xffffu, n = w[i] >> 16;
        if (!n || i + n > fe)
            return false;
        if ((op == 65 || op == 66) && n >= 4) {
            const auto pv = push_var_struct.find(w[i + 3]);
            if (pv != push_var_struct.end()) {
                if (n < 5 || !consts.count(w[i + 4]))
                    return false;
                const auto mo = member_off.find(uint64_t(pv->second) << 32 | consts[w[i + 4]]);
                if (mo == member_off.end())
                    return false;
                offsets.push_back(mo->second);
            }
        }
        if (op == 61 && n >= 4 && push_var_struct.count(w[i + 3]))
            return false; // a load of the whole block
        i += n;
    }
    return true;
}
bool spirv_push_member_in(const std::vector<uint32_t>& w, uint32_t lo, uint32_t hi) {
    for (size_t i = 5; i < w.size();) {
        const uint32_t op = w[i] & 0xffffu, n = w[i] >> 16;
        if (!n || i + n > w.size())
            return true;
        if (op == 72 && n >= 5 && w[i + 3] == 35 && w[i + 4] >= lo && w[i + 4] < hi) // OpMemberDecorate Offset
            return true;
        i += n;
    }
    return false;
}
} // namespace

// The interface words (location L component C at bit 4L + C) of a pixel shader's declared inputs.
InterfaceWords native_input_words(const std::vector<uint32_t>& spirv) {
    InterfaceWords w;
    for (const IfaceSlot& s : spirv_interface(spirv, 1))
        for (uint32_t c = s.comp; c < s.comp + s.width && c < 4u; ++c) {
            const uint32_t bit = 4u * s.loc + c;
            if (bit < 128u)
                w.bits[bit >> 6] |= 1ull << (bit & 63u);
        }
    return w;
}

VkPipeline build_native_pairing(XsDevice* dev, const GraphicsPipelineDesc& d, const void* ps_ptr, uint64_t ps_size,
                                const void* ms_ptr, uint64_t ms_size, TranslationContext mc, const ProgramTranslation& p1,
                                const HeapGraphicsPipeline& hp_translated, VkPipeline& rest_out) {
    rest_out = VK_NULL_HANDLE;
    auto refuse = [&](const char* why) {
        std::fprintf(stderr, "[gfx] native pixel pairing for MS %016llx PS %016llx: not built (%s)\n",
                     static_cast<unsigned long long>(d.ms.hash_fnv1a), static_cast<unsigned long long>(d.ps.hash_fnv1a),
                     why);
        return VkPipeline(VK_NULL_HANDLE);
    };
    TranslationContext tc = make_translation_context(dev);
    configure_stage_translation(tc, ProgramStage::Pixel, vertex_translation_payload(true, false), false);
    tc.dual_src_blend = blends_dual_source(d);
    tc.full_precision_rt_mask = full_precision_rt_mask(d);
    const bool v1lean = natpix_v1lean(); // gate 69 bisect: lean copy-mesh + translated pixel shader, all v1
    tc.native_ps = v1lean ? 0 : 1;
    ProgramTranslation nps;
    if (!find_translation(d.ps.hash_fnv1a, ps_ptr, ps_size, tc, nps))
        return refuse("no native pixel translation");
    if (!v1lean && !nps.native_abi)
        return refuse("the pixel override is not native-v1");
    if (!v1lean && spirv_push_member_in(nps.spirv, 152, 168))
        return refuse("the native pixel shader declares push bytes 152..167");
    mc.mesh_split = v1lean ? 2 : 4; // lean, its words at 152/160 (v1lean: at 64)
    ProgramTranslation copy2;
    if (!find_translation(d.ms.hash_fnv1a, ms_ptr, ms_size, mc, copy2))
        return refuse("no lean copy-mesh translation");
    if (copy2.split_record_words != p1.split_record_words)
        return refuse("lean copy-mesh record layout differs");
    if (const std::string b = v1lean ? std::string() : spirv_referenced_binding(copy2.spirv); !b.empty())
        return refuse(("the lean copy-mesh uses a descriptor binding (" + b + ")").c_str());
    {   // the native root arguments fill bytes 0..151: the copy-mesh may read only its own words (152..167)
        std::vector<uint32_t> offs;
        if (!spirv_push_accesses(copy2.spirv, offs))
            return refuse("the lean copy-mesh's push accesses are not all constant members");
        for (const uint32_t o : offs)
            if (!v1lean && (o < 152u || o >= 168u))
                return refuse("the lean copy-mesh reads push bytes outside 152..167");
        if (offs.empty())
            return refuse("the lean copy-mesh reads no record words");
    }
    if (!v1lean && (!mc.prune_outputs || !mc.live_outputs.contains(native_input_words(nps.spirv))))
        return refuse("the copy-mesh's live outputs miss components the native pixel shader reads"); // gate 70
    const std::vector<IfaceSlot> outs = spirv_interface(copy2.spirv, 3), ins = spirv_interface(nps.spirv, 1);
    for (const IfaceSlot& in : ins)
        for (uint32_t c = in.comp; c < in.comp + in.width; ++c) {
            bool covered = false;
            for (const IfaceSlot& o : outs)
                covered |= o.loc == in.loc && o.per_prim == in.per_prim && c >= o.comp && c < o.comp + o.width;
            if (!covered)
                return refuse("a native pixel input component the copy-mesh does not write");
        }
    if (const char* dd = std::getenv("GFX_NATPIX_DUMP_DIR"); dd && *dd) { // gate 77: the exact SPIR-V the driver gets
        auto put = [&](const char* tag, const std::vector<uint32_t>& w) {
            char path[1024];
            std::snprintf(path, sizeof path, "%s/%016llx_%016llx_%s.spv", dd, static_cast<unsigned long long>(d.ms.hash_fnv1a),
                          static_cast<unsigned long long>(d.ps.hash_fnv1a), tag);
            if (FILE* f = std::fopen(path, "wb")) {
                std::fwrite(w.data(), 4, w.size(), f);
                std::fclose(f);
            }
        };
        put("native_ps", nps.spirv);
        put("copy_mesh", copy2.spirv);
        char path[1024];
        std::snprintf(path, sizeof path, "%s/%016llx_%016llx_spec.txt", dd, static_cast<unsigned long long>(d.ms.hash_fnv1a),
                      static_cast<unsigned long long>(d.ps.hash_fnv1a));
        if (FILE* f = std::fopen(path, "w")) {
            std::fprintf(f, "native_ps specialisation (%zu):\n", nps.specialisation.size());
            for (const auto& [id, v] : nps.specialisation)
                std::fprintf(f, "  id %u = %u\n", id, v);
            std::fprintf(f, "copy_mesh specialisation (%zu):\n", copy2.specialisation.size());
            for (const auto& [id, v] : copy2.specialisation)
                std::fprintf(f, "  id %u = %u\n", id, v);
            std::fprintf(f, "dual_src_blend %d quad_sample_mask %d\n", int(tc.dual_src_blend), int(tc.quad_sample_mask));
            std::fclose(f);
        }
    }
    HeapGraphicsPipeline hp = hp_translated;
    hp.stage_count = 0;
    hp.stages[hp.stage_count++] = {VK_SHADER_STAGE_MESH_BIT_EXT, &copy2.spirv, &copy2.specialisation,
                                   copy2.full_subgroups, copy2.required_subgroup_size, !v1lean};
    hp.stages[hp.stage_count++] = {VK_SHADER_STAGE_FRAGMENT_BIT, &nps.spirv, &nps.specialisation, false,
                                   graphics_required_subgroup(ProgramStage::Pixel, nps), !v1lean};
    // the complement (mode 5): the twin's translated pair, its copy-mesh drawing only the groups without a record
    mc.mesh_split = 5;
    ProgramTranslation copy5;
    if (!find_translation(d.ms.hash_fnv1a, ms_ptr, ms_size, mc, copy5))
        return refuse("no complement copy-mesh translation");
    if (copy5.split_record_words != p1.split_record_words)
        return refuse("complement copy-mesh record layout differs");
    HeapGraphicsPipeline hr = hp_translated;
    hr.stages[0].spirv = &copy5.spirv;
    hr.stages[0].specialisation = &copy5.specialisation;
    std::string why;
    const VkPipeline rest = dev->ctx->create_heap_graphics_pipeline(hr, why, dev->vk_cache, nullptr, "native pairing rest");
    if (!rest)
        return refuse(("complement: " + why).c_str());
    const VkPipeline pipe = dev->ctx->create_heap_graphics_pipeline(hp, why, dev->vk_cache, nullptr, "native pixel pairing");
    if (!pipe)
        return refuse(why.c_str());
    rest_out = rest;
    std::fprintf(stderr, "[gfx] native pixel pairing ready: MS %016llx PS %016llx (%zu native inputs)\n",
                 static_cast<unsigned long long>(d.ms.hash_fnv1a), static_cast<unsigned long long>(d.ps.hash_fnv1a),
                 ins.size());
    return pipe;
}

// The twins' build (both pipelines, in the background): listed twins (GFX_SPLIT_GEOMETRY) always, automatic ones
// (gate 63) when the footprint law and the write facts allow (else the verdict is kept and nothing is compiled).
void build_split_twin(XsDevice* dev, const std::shared_ptr<PipelineEntry>& entry,
                      const std::shared_ptr<SavedGraphicsDesc>& saved, bool auto_twin) {
        const GraphicsPipelineDesc& d = saved->desc;
        auto fail = [&](const std::string& why) {
            std::fprintf(stderr, "[gfx] split twin for MS %016llx (%s): %s\n",
                         static_cast<unsigned long long>(d.ms.hash_fnv1a), entry->identity.c_str(), why.c_str());
        };
        const auto& ps_bytes = saved->stage_bytes[4];
        const auto& ms_bytes = saved->stage_bytes[5];
        const void* ps_ptr = ps_bytes.empty() ? d.ps.guest_ptr : ps_bytes.data();
        const uint64_t ps_size = ps_bytes.empty() ? d.ps.size_bytes : ps_bytes.size();
        const void* ms_ptr = ms_bytes.empty() ? d.ms.guest_ptr : ms_bytes.data();
        const uint64_t ms_size = ms_bytes.empty() ? d.ms.size_bytes : ms_bytes.size();
        TranslationContext tc = make_translation_context(dev);
        configure_stage_translation(tc, ProgramStage::Pixel, vertex_translation_payload(true, false), false);
        tc.dual_src_blend = blends_dual_source(d);
        tc.full_precision_rt_mask = full_precision_rt_mask(d);
        ProgramTranslation ps;
        if (!find_translation(d.ps.hash_fnv1a, ps_ptr, ps_size, tc, ps))
            return fail("no pixel translation: " + ps.refusal);
        // gate 70 (5B): with the native pixel pairing on, the twin's copy-meshes and phase 1 keep the components the
        // native pixel shader reads as well (its code reads interpolants the translated one does not, e.g. TEXCOORD7
        // at location 6 .w): live outputs = translated loads | native declared inputs. Both A/B phases share them.
        InterfaceWords live = ps.input_words;
        if (std::getenv("GFX_NATIVE_PS_DIR") && !natpix_v1lean() && (!natpix_only() || natpix_only() == d.ms.hash_fnv1a) &&
            (!natpix_only_ps() || natpix_only_ps() == d.ps.hash_fnv1a)) {
            TranslationContext ntc = tc;
            ntc.native_ps = 1;
            ProgramTranslation nps;
            if (find_translation(d.ps.hash_fnv1a, ps_ptr, ps_size, ntc, nps) && nps.native_abi)
                live = live | native_input_words(nps.spirv);
        }
        TranslationContext mc = make_translation_context(dev);
        configure_stage_translation(mc, ProgramStage::Mesh, vertex_translation_payload(true, false), false, &live);
        ProgramTranslation copy, p1;
        mc.mesh_split = 3; // the copy-mesh with the program's body in place for a group without a record (exact)
        if (!find_translation(d.ms.hash_fnv1a, ms_ptr, ms_size, mc, copy))
            return fail("no copy-mesh translation: " + copy.refusal);
        mc.mesh_split = 1;
        if (!find_translation(d.ms.hash_fnv1a, ms_ptr, ms_size, mc, p1))
            return fail("no phase-1 translation: " + p1.refusal);
        if (!copy.split_record_words || copy.split_record_words != p1.split_record_words)
            return fail("record layouts disagree (" + std::to_string(copy.split_record_words) + " vs " +
                        std::to_string(p1.split_record_words) + " words)");
        {   // gate 63 (M4B): the footprint law's meshlets in flight (49,152 B / (max vertices x 4 B x recorded channels
            // + max primitives x 3 B + shared memory)) and the mesh program's own writes; automatic twins need <= the
            // knob (GFX_SPLIT_AUTO_MAX_INFLIGHT, default 2) and no memory writes at all
            const uint32_t chans = p1.split_record_words > 129u ? (p1.split_record_words - 129u) / 128u : 0u;
            const uint64_t foot = uint64_t(copy.mesh_max_vertices) * 4u * chans + uint64_t(copy.mesh_max_primitives) * 3u +
                                  copy.shared_bytes;
            const uint32_t inflight = foot ? uint32_t(49152u / foot) : 99u;
            int lvl = program_write_level(d.ms.hash_fnv1a);
            if (lvl < 0) { // not known yet: the program's own translation tells
                ProgramTranslation orig;
                mc.mesh_split = 0;
                if (find_translation(d.ms.hash_fnv1a, ms_ptr, ms_size, mc, orig)) {
                    program_write_note(d.ms.hash_fnv1a, orig.spirv);
                    lvl = program_write_level(d.ms.hash_fnv1a);
                }
                mc.mesh_split = 1;
            }
            const bool native = copy.native_abi || p1.native_abi;
            const bool ok = !native && lvl == 2 && inflight <= split_auto_max_inflight();
            char why[160];
            std::snprintf(why, sizeof why, "%u in flight (%u channels, %u/%u vertices/primitives, %u B shared), writes %d%s",
                          inflight, chans, copy.mesh_max_vertices, copy.mesh_max_primitives, copy.shared_bytes, lvl,
                          native ? ", native ABI" : "");
            if (auto_twin) {
                split_auto_verdict(d.ms.hash_fnv1a, d.ps.hash_fnv1a, ok, inflight);
                if (!ok) {
                    std::fprintf(stderr, "[gfx] split auto: MS %016llx PS %016llx not eligible: %s\n",
                                 static_cast<unsigned long long>(d.ms.hash_fnv1a),
                                 static_cast<unsigned long long>(d.ps.hash_fnv1a), why);
                    return;
                }
            }
            std::fprintf(stderr, "[gfx] split twin %s: MS %016llx PS %016llx %s\n", auto_twin ? "auto" : "listed",
                         static_cast<unsigned long long>(d.ms.hash_fnv1a), static_cast<unsigned long long>(d.ps.hash_fnv1a),
                         why);
        }
        HeapGraphicsPipeline hp;
        hp.mesh = true;
        hp.desc = &d;
        hp.stages[hp.stage_count++] = {VK_SHADER_STAGE_MESH_BIT_EXT, &copy.spirv, &copy.specialisation,
                                       copy.full_subgroups, copy.required_subgroup_size, copy.native_abi};
        hp.stages[hp.stage_count++] = {VK_SHADER_STAGE_FRAGMENT_BIT, &ps.spirv, &ps.specialisation, false,
                                       graphics_required_subgroup(ProgramStage::Pixel, ps), ps.native_abi};
        std::string why;
        const auto t0 = std::chrono::steady_clock::now();
        const VkPipeline cp = dev->ctx->create_heap_graphics_pipeline(hp, why, dev->vk_cache, nullptr, "split copy-mesh");
        if (!cp)
            return fail("copy-mesh pipeline: " + why);
        const VkPipeline pp = dev->ctx->create_heap_compute_pipeline(p1, why, dev->vk_cache, "split phase 1", nullptr,
                                                                     nullptr);
        if (!pp)
            return fail("phase-1 pipeline: " + why);
        auto twin = std::make_shared<SplitTwin>();
        twin->phase1 = pp;
        twin->copy = cp;
        twin->words = p1.split_record_words;
        twin->ms_hash = d.ms.hash_fnv1a;
        twin->auto_twin = auto_twin;
        twin->p1_key = 0xcbf29ce484222325ull;
        for (uint32_t w : p1.spirv)
            twin->p1_key = (twin->p1_key ^ w) * 0x100000001b3ull;
        for (size_t i = 5; i < p1.spirv.size();) { // OpSampledImage .. OpImageQuerySamples, OpImageTexelPointer
            const uint32_t op = p1.spirv[i] & 0xffffu, n = p1.spirv[i] >> 16;
            if (!n)
                break;
            // OpSampledImage..OpImageQuerySamples (every sample / fetch / gather / read / write / query), OpImageTexelPointer,
            // OpImageSparse*, OpImageSampleFootprintNV, OpColor/Depth/StencilAttachmentReadEXT
            if ((op >= 86 && op <= 107) || op == 60 || (op >= 305 && op <= 320) || op == 5283 || (op >= 4160 && op <= 4162))
                twin->reads_images = true;
            i += n;
        }
        if (std::getenv("GFX_NATIVE_PS_DIR") && (!natpix_only() || natpix_only() == d.ms.hash_fnv1a) &&
            (!natpix_only_ps() || natpix_only_ps() == d.ps.hash_fnv1a)) // gate 67 (5B)
            twin->native_copy = build_native_pairing(dev, d, ps_ptr, ps_size, ms_ptr, ms_size, mc, p1, hp, twin->native_rest);
        entry->split_twin = std::move(twin);
        entry->split_ready.store(true, std::memory_order_release);
        std::fprintf(stderr, "[gfx] split twin ready%s: MS %016llx PS %016llx, record %u words, frame %llu, built in %.0f ms (%s)\n",
                     auto_twin ? " (auto)" : "", static_cast<unsigned long long>(d.ms.hash_fnv1a),
                     static_cast<unsigned long long>(d.ps.hash_fnv1a), p1.split_record_words,
                     static_cast<unsigned long long>(dev->ctx->frame_number()),
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                     entry->identity.c_str());
}

// ---- Automatic split twins (gate 63, M4B; GFX_SPLIT_AUTO=1, off by default: g63_m4b measured -0.017 ms gpu_busy) ----
// A mesh+pixel pipeline not listed: its verdict (split_auto.txt beside the pipeline store: "ms ps eligible inflight",
// rewritten atomically, tmp + rename, whenever a verdict is new) decides at creation: eligible, its twins build at once
// (background); not eligible, never; unknown, its description is kept and its twins are built once it is bound in 3
// frames (Translator::split_auto_note_bind -> split_auto_hook), on two low-priority threads.
struct SplitAutoState {
    std::mutex mu;
    bool loaded = false;
    std::unordered_map<std::string, std::pair<bool, uint32_t>> verdict; // "ms ps" -> (eligible, in flight)
    std::condition_variable cv;
    std::deque<std::pair<std::shared_ptr<PipelineEntry>, std::shared_ptr<SavedGraphicsDesc>>> jobs;
    XsDevice* dev = nullptr;
    int workers = 0;
};
SplitAutoState& sas() {
    static SplitAutoState* s = new SplitAutoState();
    return *s;
}
std::string split_auto_path() {
    const std::string& cap = runtime_config().pipeline_capture_path;
    if (cap.empty())
        return {};
    const size_t slash = cap.find_last_of('/');
    return (slash == std::string::npos ? std::string(".") : cap.substr(0, slash)) + "/split_auto.txt";
}
std::string split_auto_key(uint64_t ms, uint64_t ps) {
    char b[40];
    std::snprintf(b, sizeof b, "%016llx %016llx", static_cast<unsigned long long>(ms), static_cast<unsigned long long>(ps));
    return b;
}
void split_auto_load_locked(SplitAutoState& s) {
    if (s.loaded)
        return;
    s.loaded = true;
    const std::string path = split_auto_path();
    if (FILE* f = path.empty() ? nullptr : std::fopen(path.c_str(), "r")) {
        char ms[24], ps[24];
        int ok = 0;
        unsigned n = 0;
        while (std::fscanf(f, "%20s %20s %d %u", ms, ps, &ok, &n) == 4)
            s.verdict[std::string(ms) + " " + ps] = {ok != 0, n};
        std::fclose(f);
    }
    std::fprintf(stderr, "[gfx] split auto: %zu verdicts from %s\n", s.verdict.size(), path.c_str());
}
void split_auto_verdict(uint64_t ms, uint64_t ps, bool ok, uint32_t inflight) {
    SplitAutoState& s = sas();
    std::lock_guard<std::mutex> lk(s.mu);
    split_auto_load_locked(s);
    auto [it, fresh] = s.verdict.emplace(split_auto_key(ms, ps), std::make_pair(ok, inflight));
    if (!fresh)
        return;
    const std::string path = split_auto_path();
    if (path.empty())
        return;
    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "w");
    if (!f)
        return;
    for (const auto& [k, v] : s.verdict)
        std::fprintf(f, "%s %d %u\n", k.c_str(), v.first ? 1 : 0, v.second);
    const bool good = std::fflush(f) == 0;
    std::fclose(f);
    if (good)
        std::rename(tmp.c_str(), path.c_str());
}
void split_auto_worker() {
    setpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)), 10);
    SplitAutoState& s = sas();
    for (;;) {
        std::pair<std::shared_ptr<PipelineEntry>, std::shared_ptr<SavedGraphicsDesc>> job;
        XsDevice* dev;
        {
            std::unique_lock<std::mutex> lk(s.mu);
            s.cv.wait(lk, [&] { return !s.jobs.empty(); });
            job = std::move(s.jobs.front());
            s.jobs.pop_front();
            dev = s.dev;
        }
        build_split_twin(dev, job.first, job.second, true);
    }
}
void split_auto_enqueue(XsDevice* dev, std::shared_ptr<PipelineEntry> entry, std::shared_ptr<SavedGraphicsDesc> saved) {
    if (entry->split_started.exchange(true))
        return;
    SplitAutoState& s = sas();
    std::lock_guard<std::mutex> lk(s.mu);
    s.dev = dev;
    s.jobs.emplace_back(std::move(entry), std::move(saved));
    while (s.workers < 2) {
        ++s.workers;
        std::thread(split_auto_worker).detach();
    }
    s.cv.notify_one();
}
// Translator::split_auto_note_bind: the pipeline was bound in its 3rd frame
void split_auto_hook(const void* com_pso) {
    const auto* p = static_cast<const XsPipelineState*>(com_pso);
    if (!p || !p->entry || p->entry->split_started.load(std::memory_order_acquire))
        return;
    std::shared_ptr<SavedGraphicsDesc> saved = std::atomic_load(&p->entry->split_saved);
    if (saved)
        split_auto_enqueue(p->dev, p->entry, std::move(saved));
}
const bool g_split_auto_hook_set = split_auto_on() ? (set_split_auto_hook(&split_auto_hook), true) : false;

void start_split_twin(XsDevice* dev, const std::shared_ptr<PipelineEntry>& entry, const GraphicsPipelineDesc& desc) {
    if (!desc.ms.present() || !desc.ps.present())
        return;
    if (!split_geometry_wants(desc.ms.hash_fnv1a)) {
        if (!split_auto_on() || entry->split_started.load(std::memory_order_acquire))
            return;
        int known = -1; // 1 eligible, 0 not, -1 no verdict yet
        {
            SplitAutoState& s = sas();
            std::lock_guard<std::mutex> lk(s.mu);
            split_auto_load_locked(s);
            const auto it = s.verdict.find(split_auto_key(desc.ms.hash_fnv1a, desc.ps.hash_fnv1a));
            if (it != s.verdict.end())
                known = it->second.first ? 1 : 0;
        }
        if (known == 0)
            return;
        std::shared_ptr<SavedGraphicsDesc> saved = make_saved_graphics_desc(desc);
        if (known == 1)
            split_auto_enqueue(dev, entry, std::move(saved)); // eligible in an earlier run: build now
        else
            std::atomic_store(&entry->split_saved, std::move(saved)); // built once bound in 3 frames
        return;
    }
    if (entry->split_started.exchange(true))
        return;
    std::shared_ptr<SavedGraphicsDesc> saved = make_saved_graphics_desc(desc);
    std::thread([dev, entry, saved] { build_split_twin(dev, entry, saved, false); }).detach();
}
} // namespace

std::shared_ptr<PipelineEntry> build_graphics(XsDevice* dev, const GraphicsPipelineDesc& desc, uint64_t rip,
                                              bool record, std::string_view compile_name, uint64_t* out_desc_hash,
                                              bool allow_prune, GraphicsBuildMissInfo* out_miss) {
    if (out_miss)
        *out_miss = {};
    std::string id;
    for (auto [name, ref] : {std::pair{"VS", &desc.vs},
                             {"PS", &desc.ps},
                             {"DS", &desc.ds},
                             {"HS", &desc.hs},
                             {"GS", &desc.gs},
                             {"AS", &desc.as},
                             {"MS", &desc.ms}})
        if (ref->present())
            id += (id.empty() ? "" : ", ") + program_identity(name, *ref);
    // The description hash does not cover the root signature; a pipeline depends on its layout (the key), not on the
    // object: the store's key mixes it in, and the identity names it.
    const uint32_t gkey = root_key_of(desc.raw_root_signature);
    char groot[32];
    std::snprintf(groot, sizeof groot, " root key 0x%x", gkey);
    const uint64_t desc_hash = hash_graphics_pipeline_desc(desc);
    if (out_desc_hash)
        *out_desc_hash = desc_hash;
    auto entry = find_or_add(dev, graphics_entry_key(desc_hash, gkey, allow_prune), false, id + groot);
    std::call_once(entry->built, [&] {
        if (out_miss)
            out_miss->newly_built = true;
        entry->static_sample_mask = desc.vk_sample_mask;
        entry->has_ps = desc.ps.present();
        entry->stage_hash[0] = desc.ms.present() ? desc.ms.hash_fnv1a : (desc.vs.present() ? desc.vs.hash_fnv1a : 0);
        entry->stage_hash[1] = desc.ps.present() ? desc.ps.hash_fnv1a : 0;
        entry->stage_hash[2] = desc.gs.present() ? desc.gs.hash_fnv1a : 0;
        {
            // Decode each graphics stage's own PRIV/RTS0 root signature so UAV table scans use
            // the shader's actual Range C table extents rather than a Q38-shared ID3D12RootSignature cache object.
            bool all_stages_decoded = true;
            bool any_stage_present = false;
            const bool checking_active = __builtin_expect(rt_registry().checking_enabled(), 0);
            std::vector<RootLayout> checking_layouts;
            std::vector<RtPoolCheckingStage> checking_stages;
            if (checking_active)
                checking_layouts.reserve(7);
            TableUavSlots merged_uavs{};
            merged_uavs.known = true;
            bool merged_unbounded = false;
            bool merged_directly_indexed = false;
            bool merged_direct_uav_img = false;
            for (const ShaderProgramRef* ref : {&desc.vs, &desc.hs, &desc.ds, &desc.gs, &desc.ps, &desc.as, &desc.ms}) {
                if (!ref->present())
                    continue;
                any_stage_present = true;
                RootLayout own;
                const uint32_t payload_idx = (ref == &desc.vs && !desc.gs.present()) ? 1u : 0u;
                const bool has_own =
                    ref->guest_ptr && decode_translated_root_signature_blob(ref->guest_ptr, ref->size_bytes, own);
                if (checking_active) {
                    const RootLayout* rl_ptr = has_own ? &checking_layouts.emplace_back(own) : nullptr;
                    checking_stages.push_back({ref->guest_ptr, ref->size_bytes, payload_idx, rl_ptr});
                }
                if (!has_own) {
                    all_stages_decoded = false;
                    continue;
                }
                if ((own.flags & kRootHeapDirectlyIndexed) != 0) {
                    merged_directly_indexed = true;
                    bool fssm_direct_uav_img = true;
                    if (!decode_fssm_direct_uav_image_access(ref->guest_ptr, ref->size_bytes, payload_idx,
                                                             fssm_direct_uav_img) ||
                        fssm_direct_uav_img)
                        merged_direct_uav_img = true;
                }
                bool stage_unbounded = false;
                const TableUavSlots su =
                    filter_stage_table_uav_slots(own, ref->guest_ptr, ref->size_bytes, payload_idx, stage_unbounded);
                if (stage_unbounded || su.overflow)
                    merged_unbounded = true;
                for (uint32_t i = 0; i < su.runs; ++i) {
                    bool dup = false;
                    for (uint32_t j = 0; j < merged_uavs.runs; ++j) {
                        if (merged_uavs.run[j].parameter == su.run[i].parameter &&
                            merged_uavs.run[j].first == su.run[i].first &&
                            merged_uavs.run[j].count == su.run[i].count) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        if (merged_uavs.runs < TableUavSlots::kMaxRuns)
                            merged_uavs.run[merged_uavs.runs++] = su.run[i];
                        else
                            merged_uavs.overflow = true;
                    }
                }
            }
            if (any_stage_present && all_stages_decoded) {
                entry->uav_slots = merged_uavs;
                entry->uav_has_unbounded = merged_unbounded || merged_uavs.overflow;
                entry->own_directly_indexed = merged_directly_indexed;
                entry->direct_uav_image_possible = merged_direct_uav_img;
            }
            if (checking_active && !checking_stages.empty())
                rt_pool_checking_register_pipeline_stages(entry.get(), checking_stages);
        }
        // --time-pipelines: one line per build (the translations, the driver's compile, the whole), for the
        // pipeline warm-up's distribution.
        const auto t_start = std::chrono::steady_clock::now();
        GraphicsBuildTiming timing{};
        struct Timed {
            const std::chrono::steady_clock::time_point& start;
            const GraphicsBuildTiming& timing;
            PipelineEntry& e;
            ~Timed() {
                FILE* f = runtime_config().log;
                if (!runtime_config().time_pipelines || !f)
                    return;
                using us = std::chrono::microseconds;
                const auto total = std::chrono::steady_clock::now() - start;
                std::fprintf(f,
                             "[pso86] total_us=%lld xlat_us=%lld driver_us=%lld save_us=%lld built=%d key=0x%016llx "
                             "code=0x%016llx spec=0x%016llx cached=%d %s\n",
                             static_cast<long long>(std::chrono::duration_cast<us>(total).count()),
                             static_cast<long long>(std::chrono::duration_cast<us>(timing.xlat).count()),
                             static_cast<long long>(std::chrono::duration_cast<us>(timing.driver).count()),
                             static_cast<long long>(std::chrono::duration_cast<us>(timing.save).count()),
                             e.pipeline != VK_NULL_HANDLE, static_cast<unsigned long long>(e.hash),
                             static_cast<unsigned long long>(timing.code_hash),
                             static_cast<unsigned long long>(timing.spec_hash), int(timing.in_cache),
                             e.identity.c_str());
            }
        } timed{t_start, timing, *entry};
        const bool rect = desc.d3d_topology_type == kConsoleRectListType;
        entry->topology_type = desc.d3d_topology_type;
        auto is_unorm_or_srgb_format = [](VkFormat fmt) noexcept {
            switch (fmt) {
            case VK_FORMAT_R8_UNORM:
            case VK_FORMAT_R8G8_UNORM:
            case VK_FORMAT_R8G8B8A8_UNORM:
            case VK_FORMAT_R8G8B8A8_SRGB:
            case VK_FORMAT_B8G8R8A8_UNORM:
            case VK_FORMAT_B8G8R8A8_SRGB:
            case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
            case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
            case VK_FORMAT_R16_UNORM:
            case VK_FORMAT_R16G16_UNORM:
            case VK_FORMAT_R16G16B16A16_UNORM:
            case VK_FORMAT_B5G6R5_UNORM_PACK16:
            case VK_FORMAT_A1R5G5B5_UNORM_PACK16:
            case VK_FORMAT_B5G5R5A1_UNORM_PACK16:
                return true;
            default:
                return false;
            }
        };
        auto factor_reads_dst = [](VkBlendFactor f, bool is_alpha) noexcept {
            switch (f) {
            case VK_BLEND_FACTOR_DST_COLOR:
            case VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR:
            case VK_BLEND_FACTOR_DST_ALPHA:
            case VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA:
                return true;
            case VK_BLEND_FACTOR_SRC_ALPHA_SATURATE:
                return !is_alpha;
            default:
                return false;
            }
        };
        auto blend_reads_dst = [&](const VkPipelineColorBlendAttachmentState& b, VkFormat fmt,
                                   bool src_alpha_is_one) noexcept {
            if (b.colorWriteMask == 0)
                return false;
            if (desc.vk_blend_state.logicOpEnable != VK_FALSE) {
                const VkLogicOp op = desc.vk_blend_state.logicOp;
                return op != VK_LOGIC_OP_CLEAR && op != VK_LOGIC_OP_COPY && op != VK_LOGIC_OP_COPY_INVERTED &&
                       op != VK_LOGIC_OP_SET;
            }
            if (!b.blendEnable)
                return false;
            const bool unorm_dst = src_alpha_is_one && is_unorm_or_srgb_format(fmt);
            const bool writes_rgb =
                (b.colorWriteMask & (VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT)) !=
                0u;
            if (writes_rgb) {
                if (b.colorBlendOp == VK_BLEND_OP_MIN || b.colorBlendOp == VK_BLEND_OP_MAX)
                    return true;
                if (factor_reads_dst(b.srcColorBlendFactor, false))
                    return true;
                const bool dst_zero = (b.dstColorBlendFactor == VK_BLEND_FACTOR_ZERO) ||
                                      (unorm_dst && b.dstColorBlendFactor == VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA);
                if (!dst_zero)
                    return true;
            }
            const bool writes_a = (b.colorWriteMask & VK_COLOR_COMPONENT_A_BIT) != 0u;
            if (writes_a) {
                if (b.alphaBlendOp == VK_BLEND_OP_MIN)
                    return true;
                if (b.alphaBlendOp == VK_BLEND_OP_MAX) {
                    // On UNORM/SRGB targets dst.a <= 1.0 and cannot be NaN, so max(1.0, dst.a) == 1.0.
                    if (!unorm_dst)
                        return true;
                } else {
                    if (factor_reads_dst(b.srcAlphaBlendFactor, true))
                        return true;
                    const bool dst_zero = (b.dstAlphaBlendFactor == VK_BLEND_FACTOR_ZERO) ||
                                          (unorm_dst && b.dstAlphaBlendFactor == VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA);
                    if (!dst_zero)
                        return true;
                }
            }
            return false;
        };
        entry->blend_mask = 0;
        entry->color_write_mask = 0;
        int ps_const_one_alpha_mask = -1;
        for (uint32_t i = 0; i < 8; ++i) {
            const VkPipelineColorBlendAttachmentState& ba = desc.vk_blend_attachments[i];
            if (ba.colorWriteMask != 0)
                entry->color_write_mask |= uint8_t(1u << i);
            const VkFormat fmt = (i < desc.vk_color_format_count) ? desc.vk_color_formats[i] : VK_FORMAT_UNDEFINED;
            bool reads = blend_reads_dst(ba, fmt, false);
            if (reads && desc.ps.present() && !blend_reads_dst(ba, fmt, true)) {
                if (ps_const_one_alpha_mask < 0)
                    ps_const_one_alpha_mask =
                        int(decode_ps_const_one_alpha_mrt_mask(desc.ps.guest_ptr, desc.ps.size_bytes, 0));
                if ((ps_const_one_alpha_mask & (1 << i)) != 0)
                    reads = false;
            }
            if (reads)
                entry->blend_mask |= uint8_t(1u << i);
        }
        const bool depth_can_fail = desc.vk_depth_stencil_state.depthTestEnable &&
                                    desc.vk_depth_stencil_state.depthCompareOp != VK_COMPARE_OP_ALWAYS;
        const bool depth_never = desc.vk_depth_stencil_state.depthTestEnable &&
                                 desc.vk_depth_stencil_state.depthCompareOp == VK_COMPARE_OP_NEVER;
        const bool depth_bounds = desc.vk_depth_stencil_state.depthBoundsTestEnable != VK_FALSE;
        entry->depth_reads = depth_can_fail || depth_bounds;
        entry->depth_writes = desc.vk_depth_stencil_state.depthWriteEnable && !depth_never;
        const bool stencil_on = desc.vk_depth_stencil_state.stencilTestEnable != VK_FALSE;
        // Points (1) and lines (2) are non-polygon primitives and always use front stencil state regardless of culling.
        const bool non_poly = desc.d3d_topology_type == 1u || desc.d3d_topology_type == 2u;
        const bool front_active = non_poly || (desc.vk_raster_state.cullMode & VK_CULL_MODE_FRONT_BIT) == 0;
        const bool back_active = !non_poly && (desc.vk_raster_state.cullMode & VK_CULL_MODE_BACK_BIT) == 0;
        auto stencil_op_rmw = [](VkStencilOp op) noexcept {
            return op != VK_STENCIL_OP_KEEP && op != VK_STENCIL_OP_REPLACE && op != VK_STENCIL_OP_ZERO;
        };
        auto face_reads = [&](const VkStencilOpState& f) noexcept {
            if (f.compareOp != VK_COMPARE_OP_ALWAYS && f.compareOp != VK_COMPARE_OP_NEVER &&
                (f.compareMask & 0xFFu) != 0u)
                return true;
            if ((f.writeMask & 0xFFu) == 0u)
                return false;
            if (f.compareOp != VK_COMPARE_OP_NEVER &&
                ((!depth_never && stencil_op_rmw(f.passOp)) ||
                 ((depth_can_fail || depth_bounds) && stencil_op_rmw(f.depthFailOp))))
                return true;
            if (f.compareOp != VK_COMPARE_OP_ALWAYS && stencil_op_rmw(f.failOp))
                return true;
            return false;
        };
        auto face_writes = [&](const VkStencilOpState& f) noexcept {
            if ((f.writeMask & 0xFFu) == 0u)
                return false;
            if (f.compareOp != VK_COMPARE_OP_NEVER &&
                ((!depth_never && f.passOp != VK_STENCIL_OP_KEEP) ||
                 ((depth_can_fail || depth_bounds) && f.depthFailOp != VK_STENCIL_OP_KEEP)))
                return true;
            if (f.compareOp != VK_COMPARE_OP_ALWAYS && f.failOp != VK_STENCIL_OP_KEEP)
                return true;
            return false;
        };
        const bool stencil_reads = stencil_on && ((front_active && face_reads(desc.vk_depth_stencil_state.front)) ||
                                                  (back_active && face_reads(desc.vk_depth_stencil_state.back)));
        const bool stencil_writes = stencil_on && ((front_active && face_writes(desc.vk_depth_stencil_state.front)) ||
                                                   (back_active && face_writes(desc.vk_depth_stencil_state.back)));
        entry->alias_rw_mask = uint32_t(entry->blend_mask) | (entry->depth_reads ? (1u << 8) : 0u) |
                               (uint32_t(entry->color_write_mask) << 9) | (entry->depth_writes ? (1u << 17) : 0u) |
                               (stencil_reads ? (1u << 18) : 0u) | (stencil_writes ? (1u << 19) : 0u);
        {
            const bool standin = desc.vk_depth_format == VK_FORMAT_D16_UNORM_S8_UINT && dev->ctx->d16s8_standin();
            PipelineDynamicState& ds = entry->dyn_state;
            ds.cull_mode = desc.vk_raster_state.cullMode;
            ds.front_face = desc.vk_raster_state.frontFace;
            ds.depth_bias_enable = desc.vk_raster_state.depthBiasEnable != VK_FALSE;
            ds.depth_bias_constant = desc.vk_raster_state.depthBiasConstantFactor * (standin ? 256.0f : 1.0f);
            ds.depth_bias_clamp = desc.vk_raster_state.depthBiasClamp;
            ds.depth_bias_slope = desc.vk_raster_state.depthBiasSlopeFactor;
            ds.depth_test_enable = desc.vk_depth_stencil_state.depthTestEnable != VK_FALSE;
            ds.depth_write_enable = desc.vk_depth_stencil_state.depthWriteEnable != VK_FALSE;
            ds.depth_compare_op = desc.vk_depth_stencil_state.depthCompareOp;
            ds.depth_bounds_test_enable = desc.vk_depth_stencil_state.depthBoundsTestEnable != VK_FALSE;
            ds.stencil_test_enable = desc.vk_depth_stencil_state.stencilTestEnable != VK_FALSE;
            ds.front_fail = desc.vk_depth_stencil_state.front.failOp;
            ds.front_pass = desc.vk_depth_stencil_state.front.passOp;
            ds.front_depth_fail = desc.vk_depth_stencil_state.front.depthFailOp;
            ds.front_compare = desc.vk_depth_stencil_state.front.compareOp;
            ds.back_fail = desc.vk_depth_stencil_state.back.failOp;
            ds.back_pass = desc.vk_depth_stencil_state.back.passOp;
            ds.back_depth_fail = desc.vk_depth_stencil_state.back.depthFailOp;
            ds.back_compare = desc.vk_depth_stencil_state.back.compareOp;
            ds.stencil_compare_mask = desc.vk_depth_stencil_state.front.compareMask;
            ds.stencil_write_mask = desc.vk_depth_stencil_state.front.writeMask;
        }
        {
            FoDynamicState& fo = entry->fo_dyn_state;
            fo.color_count = std::min<uint32_t>(desc.vk_color_format_count, 8u);
            fo.samples = desc.vk_multisample_state.rasterizationSamples;
            fo.sample_mask = desc.vk_sample_mask;
            fo.alpha_to_coverage =
                desc.ps.present() && fo.color_count > 0 && desc.vk_multisample_state.alphaToCoverageEnable != VK_FALSE;
            fo.logic_op_enable = desc.vk_blend_state.logicOpEnable != VK_FALSE;
            fo.logic_op = desc.vk_blend_state.logicOp;
            for (uint32_t i = 0; i < fo.color_count; ++i) {
                const VkFormat rfmt = dev->ctx->render_format(desc.vk_color_formats[i]);
                const VkPipelineColorBlendAttachmentState& ba = desc.vk_blend_attachments[i];
                const bool blend_on = ba.blendEnable != VK_FALSE && dev->ctx->format_supports_blend(rfmt);
                fo.blend_enable[i] = blend_on ? VK_TRUE : VK_FALSE;
                if (blend_on) {
                    fo.blend_equation[i] = {ba.srcColorBlendFactor, ba.dstColorBlendFactor, ba.colorBlendOp,
                                            ba.srcAlphaBlendFactor, ba.dstAlphaBlendFactor, ba.alphaBlendOp};
                } else {
                    fo.blend_equation[i] = {VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD,
                                            VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD};
                }
                fo.color_write_mask[i] = ba.colorWriteMask;
            }
            for (uint32_t i = fo.color_count; i < 8u; ++i) {
                fo.blend_enable[i] = VK_FALSE;
                fo.blend_equation[i] = {VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD,
                                        VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD};
                fo.color_write_mask[i] = 0u;
            }
        }
        if (rect) // the rect-list geometry stage, keyed by the vertex outputs (topology.h)
            id += ", rect list";
        entry->identity = id;
        auto refuse = [&](const std::string& why) {
            entry->refusal = "graphics pipeline (device slot 86) for " + id + ": " + why;
        };
        if (desc.vk_blend_state.logicOpEnable != VK_FALSE && !dev->ctx->logic_op()) {
            refuse("logicOp blend state requires VkPhysicalDeviceFeatures::logicOp");
            return;
        }
        for (uint32_t i = 0; i < std::min<uint32_t>(desc.vk_color_format_count, 8u); ++i) {
            const VkFormat rfmt = dev->ctx->render_format(desc.vk_color_formats[i]);
            if (rfmt == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32) {
                const VkColorComponentFlags m = desc.vk_blend_attachments[i].colorWriteMask & 0xFu;
                if (m != 0u && m != 0xFu) {
                    refuse("partial colorWriteMask on native VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 violates VUID-09116");
                    return;
                }
            }
        }
        // A mesh program takes the vertex program's place (q66: the game's stream builder 0x14086f090 retypes slot 1
        // to 0x18). The game ships no amplification program, so none is built.
        const bool mesh = desc.ms.present();
        const bool packet = dev->ctx->frame_capture().config().builds_graphics_packet(
            {entry->hash, desc.vs.hash_fnv1a, desc.ms.hash_fnv1a, desc.ps.hash_fnv1a, desc.as.hash_fnv1a,
             desc.gs.hash_fnv1a});
        HeapGraphicsPipeline p;
        if (desc.as.present() && __builtin_expect(is_program_passed_over(desc.as.hash_fnv1a), 0))
            return refuse(std::string("no translated GPU program for ") + program_identity("AS", desc.as) + ": " +
                          kPassOverRefusalMessage);
        if (desc.as.present())
            return refuse("an amplification program (subobject 0x17): the game ships none (q66), so the layer builds "
                          "no task stage");
        request_write_facts(dev, desc); // perf-frametime gate 61: split geometry's zero-cut hazard rule
        if (mesh) {
            if (desc.vs.present() || desc.hs.present() || desc.ds.present() || desc.gs.present())
                return refuse("a mesh program with a vertex, hull, domain or geometry program");
            if (rect)
                return refuse("a mesh program under topology type 0x13 (rect list), whose geometry stage follows a "
                              "vertex program");
            if (!dev->ctx->supports_mesh_shader())
                return refuse("a mesh program, and this device lacks VK_EXT_mesh_shader");
            entry->topology_type = 0;
            p.mesh = true;
            start_split_twin(dev, entry, desc); // perf-frametime: GFX_SPLIT_GEOMETRY only
        } else if (!desc.vs.present()) {
            return refuse("no vertex program");
        }
        // gate 70 (diagnostic): a pipeline with a listed census program (GFX_CENSUS_GFX) is built monolithically, so its
        // instrumented census twin can be made (VkDeviceContext::census_gfx_twin); every other pipeline keeps GPL
        const bool census_mono = census::enabled() && (census::gfx_wants(desc.ms.hash_fnv1a) ||
                                                       census::gfx_wants(desc.vs.hash_fnv1a) ||
                                                       census::gfx_wants(desc.ps.hash_fnv1a));
        if (!packet && dev->ctx->supports_gpl() && !census_mono) {
            build_graphics_gpl(dev, entry, desc, rip, record, compile_name, allow_prune, mesh, rect, timing, out_miss);
            return;
        }

        if (!packet && uses_monolithic_override(desc)) {
            // Non-GPL fallback for overridden graphics pipelines: defer materialization until first draw and persist
            // binaries in PipelineBinaryStore for fast warm restarts.
            VkPrimitiveTopology vi_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
            if (!mesh) {
                switch (desc.d3d_topology_type) {
                case 1:
                    vi_topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
                    break;
                case 2:
                    vi_topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
                    break;
                case 3:
                case kConsoleRectListType:
                    vi_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
                    break;
                case 4:
                    return refuse("patch lists (tessellation) are not built yet");
                default:
                    return refuse("topology type " + std::to_string(desc.d3d_topology_type));
                }
                if (desc.ib_strip_cut_value != 0) {
                    char cut[80];
                    std::snprintf(cut, sizeof cut, "an index strip-cut value (0x%x) is not built yet",
                                  desc.ib_strip_cut_value);
                    return refuse(cut);
                }
            }
            entry->mesh = mesh;
            auto saved = make_saved_graphics_desc(desc);
            saved->vi_topology = vi_topology;
            saved->desc_hash = desc_hash;
            saved->root_key = gkey;
            auto qmi = std::make_shared<PipelineEntry::QuadMaskGfxInfo>();
            qmi->is_gpl = false;
            qmi->mesh = mesh;
            qmi->vi_topology = vi_topology;
            qmi->non_gpl_desc = saved;
            entry->quad_mask_info = std::move(qmi);
            if (!record) {
                auto dlink = std::make_shared<DeferredGplLink>();
                dlink->mono = true;
                dlink->mono_rect = rect;
                dlink->mono_desc_hash = desc_hash;
                dlink->mono_root_key = gkey;
                dlink->mono_desc = std::move(saved);
                dlink->vi_topology = vi_topology;
                if (!compile_name.empty())
                    dlink->mono_compile_name.assign(compile_name);
                entry->deferred_gfx = std::move(dlink);
                entry->create_rip = rip;
                entry->compile_at_create = false;
                entry->gfx_deferred = true;
                if (dev->gpl_cache)
                    ++dev->gpl_cache->gfx_deferred;
                return;
            }
            const MonoGraphicsOutcome res =
                build_or_restore_mono_graphics(dev, *entry, desc, desc_hash, gkey, mesh, rect, vi_topology,
                                               compile_name, /*is_deferred=*/false, timing);
            if (!res.ok)
                return;
            timing.in_cache = res.in_cache;
            if (record && !entry->prebuild_ok)
                entry->refusal = "graphics pipeline (device slot 86) for " + entry->identity +
                                 ": pipeline binary was not persisted to PipelineBinaryStore";
            entry->ready.store(true, std::memory_order_release);
            return;
        }

        TranslationContext tc = make_translation_context(dev);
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
        p.desc = &desc;
        for (int i = 0; i < 5; ++i) {
            const Named& n = order[i];
            if (!n.ref->present())
                continue;
            configure_stage_translation(tc, n.stage, vertex_translation_payload(mesh, desc.gs.present()), rect);
            tc.dual_src_blend = n.stage == ProgramStage::Pixel && blends_dual_source(desc);
            tc.full_precision_rt_mask = n.stage == ProgramStage::Pixel ? full_precision_rt_mask(desc) : uint8_t(0);
            const auto t_x0 = std::chrono::steady_clock::now();
            const bool found = find_translation(n.ref->hash_fnv1a, n.ref->guest_ptr, n.ref->size_bytes, tc, t[i]);
            timing.xlat += std::chrono::steady_clock::now() - t_x0;
            if (!found)
                return refuse(std::string("no translated GPU program for ") + program_identity(n.name, *n.ref) +
                              (t[i].refusal.empty() ? "" : ": " + t[i].refusal));
            if (t[i].stage != n.stage)
                return refuse(std::string("the translation of the ") + n.name + " is of another stage");
            if (static const bool sg = std::getenv("GFX_SPLIT_GEOMETRY") != nullptr; sg)
            program_write_note(n.ref->hash_fnv1a, t[i].spirv); // perf-frametime gate 61
            if (t[i].needs_uniform_control_flow && !dev->ctx->supports_uniform_control_flow())
                return refuse(std::string("the translation of the ") + n.name +
                              " needs VK_KHR_shader_subgroup_uniform_control_flow, which this device lacks");
            if (t[i].needs_image_int64_atomics && !dev->ctx->supports_image_int64_atomics())
                return refuse(std::string("the translation of the ") + n.name +
                              " needs 64-bit image atomics (shaderImageInt64Atomics), which this device lacks");
            if (t[i].launch != LaunchLayout::RootRegisters)
                return refuse(std::string("the translation of the ") + n.name +
                              " reads a root table (only the builder's compute programs do)");
            if (n.stage == ProgramStage::Mesh)
                if (const std::string why = mesh_limits_refusal(t[i], dev->ctx->mesh_limits()); !why.empty())
                    return refuse(why);
            guard_sw_bvh_fallback_under_elision(dev->ctx, t[i].sw_bvh_fallback, n.ref->hash_fnv1a, t[i].program_id,
                                                n.name);
            p.stages[p.stage_count++] = {n.vk,
                                         &t[i].spirv,
                                         &t[i].specialisation,
                                         n.stage == ProgramStage::Mesh && t[i].full_subgroups,
                                         graphics_required_subgroup(n.stage, t[i]),
                                         t[i].native_abi};
            if (tc.rect_list_stage) { // the generated stage runs between the vertex and the pixel program
                if (desc.gs.present() || desc.hs.present())
                    return refuse("a rect list with its own geometry or tessellation stage");
                if (t[i].rect_stage.empty())
                    return refuse("topology type 0x13 (rect list), and the vertex program's translation did not hand "
                                  "back its rect-list stage");
                p.stages[p.stage_count++] = {
                    VK_SHADER_STAGE_GEOMETRY_BIT, &t[i].rect_stage, nullptr, false, 0, t[i].native_abi};
            }
        }
        // The set's root key is its vertex program's (q22: PS_Clear's own flags differ; the set takes VS_Clear's), or
        // its mesh program's.
        entry->root_key = t[0].root_key;
        std::string why;
        auto create = [&] {
            if (runtime_config().time_pipelines)
                for (uint32_t i = 0; i < p.stage_count; ++i) {
                    if (const auto* c = p.stages[i].spirv)
                        timing.code_hash = timing.code_hash * 31 + fnv1a(c->data(), c->size() * 4);
                    if (const auto* sp = p.stages[i].specialisation)
                        timing.spec_hash = timing.spec_hash * 31 + fnv1a(sp->data(), sp->size() * sizeof((*sp)[0]));
                }
            const auto t_d0 = std::chrono::steady_clock::now();
            const VkPipeline pipe = dev->ctx->create_heap_graphics_pipeline(
                p, why, dev->vk_cache, runtime_config().time_pipelines ? &timing.in_cache : nullptr,
                compile_name.empty() ? std::string_view(entry->identity) : compile_name);
            timing.driver += std::chrono::steady_clock::now() - t_d0;
            if (!pipe)
                return refuse(why);
            if (!record && out_miss)
                out_miss->non_gpl_compile = true;
            PipelineRtUse gfx_rt_use = PipelineRtUse::NoRt;
            for (uint32_t i = 0; i < p.stage_count; ++i)
                gfx_rt_use = combine_pipeline_rt_use(
                    gfx_rt_use, p.stages[i].spirv ? spirv_uses_ray_query(*p.stages[i].spirv) : PipelineRtUse::Unknown);
            entry->rt_use.store(gfx_rt_use, std::memory_order_release);
            entry->pipeline = pipe;
            {
                std::vector<DeclaredBufferSlot> merged;
                for (int i = 0; i < 5; ++i)
                    merge_declared_buffer_slots(merged, t[i].declared_buffer_slots);
                if (!merged.empty())
                    dev->ctx->set_pipeline_native_buffer_slots(entry.get(), merged);
            }
            if (packet) {
                auto saved = std::make_shared<GraphicsPacketPipeline>();
                saved->root_flags = desc.root_layout.flags;
                saved->bindings = p.bindings;
                saved->attributes = p.attributes;
                saved->raster = desc.vk_raster_state;
                saved->raster.pNext = nullptr;
                saved->multisample = desc.vk_multisample_state;
                saved->multisample.pNext = nullptr;
                saved->multisample.pSampleMask = nullptr;
                saved->sample_mask = desc.vk_sample_mask;
                saved->patch_control_points = p.patch_control_points;
                saved->logic_enable = desc.vk_blend_state.logicOpEnable;
                saved->logic_op = desc.vk_blend_state.logicOp;
                saved->depth_clip =
                    dev->ctx->depth_clip_enable_enabled() ? int(desc.d3d_rasterizer.depth_clip_enable != 0) : -1;
                if (saved->depth_clip >= 0)
                    saved->raster.depthClampEnable = VK_TRUE;
                saved->exact_depth_bias = dev->ctx->cmd_set_depth_bias2() != nullptr;
                saved->conservative_raster = desc.d3d_rasterizer.conservative_raster == 1;
                for (uint32_t i = 0; i < desc.vk_color_format_count; ++i) {
                    auto blend = desc.vk_blend_attachments[i];
                    if (!dev->ctx->format_supports_blend(dev->ctx->render_format(desc.vk_color_formats[i])))
                        blend.blendEnable = VK_FALSE;
                    saved->blends.push_back(blend);
                }
                saved->used_slots.known = true;
                for (const auto& stage : std::span(p.stages, p.stage_count)) {
                    const auto it = std::ranges::find_if(
                        order, [&](const auto& n) { return n.vk == stage.stage && n.ref->present(); });
                    const bool generated = it == std::end(order);
                    const auto* code = stage.spirv;
                    const auto* spec = stage.specialisation;
                    std::ostringstream description;
                    description << "key " << std::hex << entry->root_key << '\n';
                    RootLayout own;
                    if (!generated) {
                        const auto& translation = t[it - order];
                        for (const auto& [id, words] : translation.literal_sampler_words) {
                            description << "sampler " << std::dec << id << std::hex;
                            for (auto word : words)
                                description << ' ' << word;
                            description << '\n';
                        }
                        if (decode_translated_root_signature_blob(it->ref->guest_ptr, it->ref->size_bytes, own))
                            saved->root_flags |= own.flags & (kRootHeapDirectlyIndexed | kSamplerHeapDirectlyIndexed);
                        ShaderUsedTableSlots used;
                        const uint32_t payload = it->stage == ProgramStage::Vertex && !desc.gs.present() ? 1u : 0u;
                        if (decode_shader_used_table_slots(it->ref->guest_ptr, it->ref->size_bytes, payload, used)) {
                            saved->used_slots.dynamic_table_mask |= used.dynamic_table_mask;
                            for (const auto& slot : used.slots) {
                                const auto old = std::ranges::find_if(saved->used_slots.slots, [&](const auto& item) {
                                    return slot.slot == item.slot && slot.param == item.param;
                                });
                                if (old == saved->used_slots.slots.end())
                                    saved->used_slots.slots.push_back(slot);
                                else if (slot.resource_type == 3)
                                    old->resource_type = slot.resource_type;
                            }
                        } else
                            saved->used_slots.known = false;
                    }
                    saved->stages.push_back({stage.stage, generated ? 0 : it->ref->hash_fnv1a, *code, description.str(),
                                             spec ? *spec : std::vector<std::pair<uint32_t, uint32_t>>{},
                                             stage.required_subgroup_size, stage.full_subgroups, std::move(own)});
                    if (!generated) {
                        auto& captured = saved->stages.back();
                        const auto* bytes = static_cast<const uint8_t*>(it->ref->guest_ptr);
                        captured.container.assign(bytes, bytes + it->ref->size_bytes);
                        captured.payload = it->stage == ProgramStage::Vertex && !desc.gs.present() ? 1u : 0u;
                    }
                }
                std::ranges::sort(saved->used_slots.slots, {},
                                  [](const auto& s) { return std::pair(s.param, s.slot); });
                if (saved->root_flags & kRootHeapDirectlyIndexed) {
                    auto trace_pipeline = p;
                    std::vector<uint32_t> modules[6];
                    bool trace_ok = dev->ctx->native_buffer_caps().max_push_data_size >=
                                    xlat::kHeapTracePushOffset + sizeof(uint64_t);
                    std::string trace_why = trace_ok ? "" : "insufficient graphics push data for heap trace";
                    for (uint32_t i = 0; trace_ok && i < p.stage_count; ++i) {
                        modules[i] = *p.stages[i].spirv;
                        trace_ok = xlat::instrument_heap_trace(modules[i], xlat::kHeapTracePushOffset, trace_why);
                        trace_pipeline.stages[i].spirv = &modules[i];
                    }
                    if (trace_ok) {
                        entry->heap_trace = std::make_unique<PipelineEntry::HeapTracePipeline>();
                        entry->heap_trace->pipeline = dev->ctx->create_heap_graphics_pipeline(
                            trace_pipeline, trace_why, VK_NULL_HANDLE, nullptr, entry->identity);
                    }
                    if (!entry->heap_trace || !entry->heap_trace->pipeline) {
                        char quoted[512];
                        DIAG(gpu_vk_error, "operation=graphics_packet_trace text=%s",
                             diag::quote(quoted, sizeof quoted, trace_why.c_str()));
                    }
                }
                entry->graphics_packet = std::move(saved);
            }
            entry->prebuild_ok = true;
            entry->mesh = mesh;
            if (!record) {
                auto qmi = std::make_shared<PipelineEntry::QuadMaskGfxInfo>();
                qmi->is_gpl = false;
                qmi->mesh = mesh;
                qmi->vi_topology = p.topology;
                qmi->non_gpl_desc = make_saved_graphics_desc(desc);
                qmi->non_gpl_desc->vi_topology = p.topology;
                entry->quad_mask_info = std::move(qmi);
            }
            if (!packet && __builtin_expect(pgo_specialize_enabled() && desc.ps.present(), 0))
                pgo_register_graphics_non_gpl_pso(dev, entry.get(), desc, mesh, rect, recipe_from_translation(t[4]));
            entry->ready.store(true, std::memory_order_release);
            ++dev->pipelines_built;
            const auto t_s0 = std::chrono::steady_clock::now();
            save_pipeline_cache_now_and_then(dev);
            timing.save += std::chrono::steady_clock::now() - t_s0;
        };
        if (mesh) // it fetches its own vertices: no input layout, topology or strip cut applies (q66)
            return create();
        vertex_input_for(desc.input_elements, t[0].inputs, p.bindings, p.attributes, entry->vertex_bindings, why);
        if (!why.empty())
            return refuse(why);
        switch (desc.d3d_topology_type) {
        case 1:
            p.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
            break;
        case 2:
            p.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
            break;
        case 3:
        case kConsoleRectListType:
            p.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
            break;
        case 4:
            return refuse("patch lists (tessellation) are not built yet");
        default:
            return refuse("topology type " + std::to_string(desc.d3d_topology_type));
        }
        // D3D12's strip-cut value is primitive restart; no traced pipeline sets it, so it is
        // refused rather than dropped (a cut index would be drawn as a vertex).
        if (desc.ib_strip_cut_value != 0) {
            char cut[80];
            std::snprintf(cut, sizeof cut, "an index strip-cut value (0x%x) is not built yet", desc.ib_strip_cut_value);
            return refuse(cut);
        }
        create();
    });
    if (!entry->gfx_deferred && !entry->pipeline && !record)
        refused_at_creation(*entry, rip);
    return entry;
}

// Materializes a compute PipelineEntry from (1) prewarmed manifest pool, (2) PipelineBinaryStore, or
// (3) TranslationProvider + Vulkan compile. Used both by on-demand first-dispatch materialization and by offline
// prebuild.

} // namespace host::gfx::pipeline_detail
