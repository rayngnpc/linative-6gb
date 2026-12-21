// Filling the pipeline store from the shipped list (shipped_fill.h).

#include "shipped_fill.h"
#include "translation.h"

#include "diag/diag.h"
#include "gfx/d3d12_xs.h"
#include "gfx/desc/pipeline_desc.h"
#include "gfx/desc/root_signature.h"
#include "gfx/gfx_abi.h"
#include "gfx/memory/heavy_compile_lock.h"
#include "gfx/prepare_stats.h"
#include "gfx/vk_backend.h"
#include "os/file.h"
#include "os/self.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <queue>
#include <thread>

namespace host::app {
// translation_cache.cpp (kept out of this file's includes: it is a translator digest input)
void translation_cache_stats_for_test(size_t& out_entries, size_t& out_bytes, uint64_t& out_hits, uint64_t& out_misses,
                                      uint64_t& out_coalesced, uint64_t& out_evictions);
namespace {
namespace ps = gfx::prepare_stats;
// Inclusive time of one kind of prebuild call (Prepare's timing summary).
struct VariantClock {
    const char* name;
    std::atomic<uint64_t> builds{0}, us{0};
    template <class F>
    auto operator()(F&& f) {
        if (!ps::on())
            return f();
        const auto t = std::chrono::steady_clock::now();
        auto r = f();
        builds.fetch_add(1, std::memory_order_relaxed);
        us.fetch_add(uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t)
                                  .count()),
                     std::memory_order_relaxed);
        return r;
    }
};

// A built row's detail when the capture did not name the program: its library is keyed by the defaults.
constexpr const char* kGuessed = "state guessed: the game's captured descriptions do not name the program";

uint32_t u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

// A signature element's format, four 32-bit values of its class: what a vertex layout gives each input and a
// pixel program's target holds (DXGI 2, 3, 4: R32G32B32A32 float, uint, sint).
struct Format {
    uint32_t dxgi;
    VkFormat vk;
};
Format format_of(uint32_t component_type) {
    return component_type == 1   ? Format{3, VK_FORMAT_R32G32B32A32_UINT}
           : component_type == 2 ? Format{4, VK_FORMAT_R32G32B32A32_SINT}
                                 : Format{2, VK_FORMAT_R32G32B32A32_SFLOAT};
}

bool ieq_ascii(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size())
        return false;
    for (size_t i = 0; i < a.size(); ++i) {
        auto lo = [](unsigned char c) noexcept -> unsigned char {
            return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c + ('a' - 'A')) : c;
        };
        if (lo(static_cast<unsigned char>(a[i])) != lo(static_cast<unsigned char>(b[i])))
            return false;
    }
    return true;
}

uint8_t pixel_sv_target_mask(const std::vector<uint8_t>& ps_c, bool& rt0_is_float) {
    rt0_is_float = true;
    std::vector<SignatureElement> sig;
    if (!container_signature(ps_c, "OSG1", sig))
        return 0;
    uint8_t mask = 0;
    for (const SignatureElement& e : sig) {
        if (e.index >= 8u)
            continue;
        if (e.system_value == 64u /*D3D_NAME_TARGET*/ || ieq_ascii(e.semantic, "SV_Target")) {
            mask |= uint8_t(1u << e.index);
            if (e.index == 0u)
                rt0_is_float = (e.component_type != 1u && e.component_type != 2u);
        }
    }
    return mask;
}

bool is_dual_src_blend(const gfx::GraphicsPipelineDesc& d) noexcept {
    const VkPipelineColorBlendAttachmentState& a = d.vk_blend_attachments[0];
    if (!a.blendEnable)
        return false;
    auto is_src1 = [](VkBlendFactor f) noexcept {
        return f == VK_BLEND_FACTOR_SRC1_COLOR || f == VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR ||
               f == VK_BLEND_FACTOR_SRC1_ALPHA || f == VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
    };
    return is_src1(a.srcColorBlendFactor) || is_src1(a.dstColorBlendFactor) || is_src1(a.srcAlphaBlendFactor) ||
           is_src1(a.dstAlphaBlendFactor);
}

// Clones `d` into a single-RT dual-source-blended variant (`BlendEnable = TRUE; DestBlend = SRC1_COLOR`) for warming
// 2-output (`SV_Target0` + `SV_Target1`) pixel shaders ahead of gameplay. Dual-source blending requires a single
// render target; when `has_captured_state` is false (stage_desc guessed R32G32B32A32_FLOAT), default RT0 to
// DXGI_FORMAT_R16G16B16A16_FLOAT (10) so `full_precision_rt_mask == 0` matches standard FP16/8-bit/10-bit targets.
gfx::GraphicsPipelineDesc make_dual_src_variant(const gfx::GraphicsPipelineDesc& d, bool has_captured_state) {
    gfx::GraphicsPipelineDesc dual = d;
    dual.d3d_blend.independent_blend_enable = 0;
    auto& rt0 = dual.d3d_blend.render_target[0];
    rt0.blend_enable = 1;
    rt0.logic_op_enable = 0;
    rt0.src_blend = 2;         // D3D12_BLEND_ONE
    rt0.dest_blend = 16;       // D3D12_BLEND_SRC1_COLOR
    rt0.blend_op = 1;          // D3D12_BLEND_OP_ADD
    rt0.src_blend_alpha = 2;   // D3D12_BLEND_ONE
    rt0.dest_blend_alpha = 18; // D3D12_BLEND_SRC1_ALPHA
    rt0.blend_op_alpha = 1;    // D3D12_BLEND_OP_ADD
    rt0.render_target_write_mask = 0xf;
    dual.d3d_rt_formats.num_render_targets = 1;
    for (uint32_t i = 1; i < 8; ++i)
        dual.d3d_rt_formats.rt_formats[i] = 0;
    if (!has_captured_state || dual.d3d_rt_formats.rt_formats[0] == 0)
        dual.d3d_rt_formats.rt_formats[0] = 10; // DXGI_FORMAT_R16G16B16A16_FLOAT
    gfx::map_graphics_pipeline_desc(dual, 0);
    return dual;
}

gfx::GraphicsPipelineDesc pixel_only_stage_desc(const std::vector<uint8_t>& ps_c, uint64_t ps_hash,
                                                const gfx::GraphicsPipelineDesc* state = nullptr) {
    gfx::GraphicsPipelineDesc d;
    for (auto& rt : d.d3d_blend.render_target)
        rt = {0, 0, 2, 1, 1, 2, 1, 1, 5, 0xf, {}};              // off, ONE, ZERO, ADD, NOOP, all channels
    d.d3d_rasterizer = {3, 1, 0, 0, 0.0f, 0.0f, 1, 0, 0, 0, 0}; // solid, no cull, depth clip on
    d.d3d_depth_stencil.depth_func = 8;
    d.d3d_depth_stencil.stencil_read_mask = d.d3d_depth_stencil.stencil_write_mask = 0xff;
    d.d3d_depth_stencil.front_face = d.d3d_depth_stencil.back_face = {1, 1, 1, 8};
    d.d3d_topology_type = 3;
    d.ps = {ps_c.data(), ps_c.size(), ps_hash};
    if (state) {
        d.d3d_blend = state->d3d_blend;
        d.sample_mask = state->sample_mask;
        d.d3d_sample_desc = state->d3d_sample_desc;
        d.d3d_rt_formats = state->d3d_rt_formats;
        d.d3d_dsv_format = state->d3d_dsv_format;
    } else {
        std::vector<SignatureElement> sig;
        if (container_signature(ps_c, "OSG1", sig))
            for (const SignatureElement& e : sig) {
                if (ieq_ascii(e.semantic, "SV_Target") && e.index < 8) {
                    d.d3d_rt_formats.rt_formats[e.index] = format_of(e.component_type).dxgi;
                    d.d3d_rt_formats.num_render_targets = std::max(d.d3d_rt_formats.num_render_targets, e.index + 1);
                }
            }
        for (uint32_t i = 0; i < d.d3d_rt_formats.num_render_targets; ++i)
            if (!d.d3d_rt_formats.rt_formats[i])
                d.d3d_rt_formats.rt_formats[i] = 2;
    }
    gfx::map_graphics_pipeline_desc(d, 0);
    return d;
}

gfx::GraphicsPipelineDesc metadata_pr_desc(StageKind kind, uint64_t hash, uint32_t size, uint8_t raster) {
    static const uint8_t kNamed = 0;
    gfx::GraphicsPipelineDesc d;
    const gfx::ShaderProgramRef ref{&kNamed, size, hash};
    (kind == StageKind::mesh ? d.ms : d.vs) = ref;
    d.uses_mesh_pipeline = kind == StageKind::mesh;
    for (auto& rt : d.d3d_blend.render_target)
        rt = {0, 0, 2, 1, 1, 2, 1, 1, 5, 0xf, {}};
    d.d3d_rasterizer = {3, 1, 0, 0, 0.0f, 0.0f, 1, 0, 0, 0, 0};
    d.d3d_rasterizer.depth_clip_enable = !(raster & raster_no_depth_clip);
    d.d3d_rasterizer.conservative_raster = (raster & raster_conservative) ? 1 : 0;
    d.d3d_depth_stencil.depth_func = 8;
    d.d3d_depth_stencil.stencil_read_mask = d.d3d_depth_stencil.stencil_write_mask = 0xff;
    d.d3d_depth_stencil.front_face = d.d3d_depth_stencil.back_face = {1, 1, 1, 8};
    d.d3d_topology_type = 3;
    gfx::map_graphics_pipeline_desc(d, 0);
    return d;
}

gfx::GraphicsPipelineDesc metadata_ps_desc(const ShippedStage& st, const gfx::GraphicsPipelineDesc* state) {
    static const uint8_t kNamed = 0;
    gfx::GraphicsPipelineDesc d;
    for (auto& rt : d.d3d_blend.render_target)
        rt = {0, 0, 2, 1, 1, 2, 1, 1, 5, 0xf, {}};
    d.d3d_rasterizer = {3, 1, 0, 0, 0.0f, 0.0f, 1, 0, 0, 0, 0};
    d.d3d_depth_stencil.depth_func = 8;
    d.d3d_depth_stencil.stencil_read_mask = d.d3d_depth_stencil.stencil_write_mask = 0xff;
    d.d3d_depth_stencil.front_face = d.d3d_depth_stencil.back_face = {1, 1, 1, 8};
    d.d3d_topology_type = 3;
    d.ps = {&kNamed, st.size, st.hash};
    if (state) {
        d.d3d_blend = state->d3d_blend;
        d.sample_mask = state->sample_mask;
        d.d3d_sample_desc = state->d3d_sample_desc;
        d.d3d_rt_formats = state->d3d_rt_formats;
        d.d3d_dsv_format = state->d3d_dsv_format;
    } else {
        d.d3d_rt_formats.num_render_targets = st.ps_default_num_rts;
        std::memcpy(d.d3d_rt_formats.rt_formats, st.ps_default_rt_formats, sizeof d.d3d_rt_formats.rt_formats);
    }
    gfx::map_graphics_pipeline_desc(d, 0);
    return d;
}

} // namespace

// The vertex program's inputs come from its own input signature (one per element of slot 0, 16 bytes apart; system
// values are not fetched).
gfx::GraphicsPipelineDesc stage_desc(void* root, StageKind pre, const std::vector<uint8_t>& pre_c, uint64_t pre_hash,
                                     const std::vector<uint8_t>* ps_c, uint64_t ps_hash, uint8_t raster,
                                     const gfx::GraphicsPipelineDesc* state) {
    gfx::GraphicsPipelineDesc d;
    d.raw_root_signature = root;
    const gfx::ShaderProgramRef pre_ref{pre_c.data(), pre_c.size(), pre_hash};
    (pre == StageKind::mesh ? d.ms : d.vs) = pre_ref;
    d.uses_mesh_pipeline = pre == StageKind::mesh;
    for (auto& rt : d.d3d_blend.render_target)
        rt = {0, 0, 2, 1, 1, 2, 1, 1, 5, 0xf, {}};              // off, ONE, ZERO, ADD, NOOP, all channels
    d.d3d_rasterizer = {3, 1, 0, 0, 0.0f, 0.0f, 1, 0, 0, 0, 0}; // solid, no cull, depth clip on
    d.d3d_rasterizer.depth_clip_enable = !(raster & raster_no_depth_clip);
    d.d3d_rasterizer.conservative_raster = (raster & raster_conservative) ? 1 : 0;
    d.d3d_depth_stencil.depth_func = 8;
    d.d3d_depth_stencil.stencil_read_mask = d.d3d_depth_stencil.stencil_write_mask = 0xff;
    d.d3d_depth_stencil.front_face = d.d3d_depth_stencil.back_face = {1, 1, 1, 8};
    d.d3d_topology_type = 3;
    std::vector<SignatureElement> sig;
    if (pre == StageKind::vertex && container_signature(pre_c, "ISG1", sig))
        for (const SignatureElement& e : sig) {
            if (e.system_value)
                continue;
            const Format f = format_of(e.component_type);
            d.input_elements.push_back(
                {e.semantic, e.index, f.dxgi, f.vk, 0, uint32_t(16 * d.input_elements.size()), false, 0});
        }
    if (ps_c && state) {
        // What the fragment library depends on, as the game draws the program: its targets, their blending and samples.
        d.ps = {ps_c->data(), ps_c->size(), ps_hash};
        d.d3d_blend = state->d3d_blend;
        d.sample_mask = state->sample_mask;
        d.d3d_sample_desc = state->d3d_sample_desc;
        d.d3d_rt_formats = state->d3d_rt_formats;
        d.d3d_dsv_format = state->d3d_dsv_format;
    } else if (ps_c) {
        d.ps = {ps_c->data(), ps_c->size(), ps_hash};
        if (container_signature(*ps_c, "OSG1", sig))
            for (const SignatureElement& e : sig) {
                if (ieq_ascii(e.semantic, "SV_Target") && e.index < 8) {
                    d.d3d_rt_formats.rt_formats[e.index] = format_of(e.component_type).dxgi;
                    d.d3d_rt_formats.num_render_targets = std::max(d.d3d_rt_formats.num_render_targets, e.index + 1);
                }
            }
        for (uint32_t i = 0; i < d.d3d_rt_formats.num_render_targets; ++i)
            if (!d.d3d_rt_formats.rt_formats[i])
                d.d3d_rt_formats.rt_formats[i] = 2;
    }
    gfx::map_graphics_pipeline_desc(d, 0);
    return d;
}

namespace {
// A description of the capture with its programs named (their bytes are not needed to map it or key it).
gfx::GraphicsPipelineDesc mapped(const gfx::CapturedPipeline& c) {
    static const uint8_t named = 0;
    gfx::GraphicsPipelineDesc d = c.desc;
    for (int i = 0; i < 7; ++i)
        *gfx::stage_refs(d, i) = {c.program_hash[i] ? &named : nullptr, c.program_size[i], c.program_hash[i]};
    gfx::map_graphics_pipeline_desc(d, 0);
    return d;
}
std::pair<uint64_t, uint64_t> fs_key(const gfx::GraphicsPipelineDesc& d) {
    const gfx::GraphicsPipelineStoreKeys k = gfx::graphics_pipeline_store_keys(d);
    return {k.fs_lo, k.fs_hi};
}
} // namespace

CapturedState captured_state(const gfx::PipelineCapture& cap) {
    CapturedState s;
    s.descriptions = cap.pipelines.size();
    std::unordered_map<uint64_t, std::vector<std::pair<uint64_t, uint64_t>>> keys; // per pixel program: taken
    for (const gfx::CapturedPipeline& c : cap.pipelines) {
        const gfx::GraphicsPipelineDesc d = mapped(c);
        if (const uint64_t pre = c.program_hash[6] ? c.program_hash[6] : c.program_hash[0]) {
            s.pre.insert(pre);
            const uint8_t flags = uint8_t((d.d3d_rasterizer.depth_clip_enable ? 0 : raster_no_depth_clip) |
                                          (d.d3d_rasterizer.conservative_raster ? raster_conservative : 0));
            std::vector<uint8_t>& sets = s.raster[pre];
            if (flags && std::find(sets.begin(), sets.end(), flags) == sets.end())
                sets.push_back(flags);
        }
        if (const uint64_t ps = c.program_hash[1]) {
            std::vector<std::pair<uint64_t, uint64_t>>& taken = keys[ps];
            if (const auto k = fs_key(d); std::find(taken.begin(), taken.end(), k) == taken.end()) {
                taken.push_back(k);
                s.pixel[ps].push_back(c.desc);
            }
        }
    }
    return s;
}

int run_prebuild_pgo(const std::filesystem::path& witness_file, const std::filesystem::path& rpf,
                     const std::filesystem::path& capture_file, const std::string& tag, unsigned threads) {
    const auto start = std::chrono::steady_clock::now();
    std::vector<gfx::PgoWitness> rows;
    if (!gfx::read_pgo_witnesses(witness_file.string(), rows)) {
        char q[256];
        DIAG(shipped_pgo_error, "why=bad_witness_file path=%s",
             diag::quote(q, sizeof q, witness_file.string().c_str()));
        return 2;
    }
    if (!gfx::active_device() || !gfx::active_device()->binary_store()) {
        DIAG(shipped_pgo_error, "why=no_binary_store");
        return 2;
    }
    const auto list = read_shipped_list(rpf, package_shaders_archive());
    if (!list.bad.empty()) {
        char q[256];
        DIAG(shipped_pgo_error, "why=bad_shipped_list text=%s", diag::quote(q, sizeof q, list.bad.c_str()));
        return 2;
    }
    std::map<std::pair<bool, uint64_t>, const ShippedStage*> shipped;
    for (const auto& s : list.stages)
        if (s.kind == StageKind::pixel || s.kind == StageKind::compute)
            shipped.emplace(std::pair(s.kind == StageKind::compute, s.hash), &s);
    CapturedState captured;
    if (std::any_of(rows.begin(), rows.end(), [](const auto& w) { return !w.compute; })) {
        std::string why;
        gfx::PipelineCapture capture;
        if (gfx::read_pipeline_capture(capture_file.string(), tag, capture, why))
            captured = captured_state(capture);
        else {
            char q[256];
            DIAG(shipped_pgo_warning, "why=fragment_state_unavailable text=%s", diag::quote(q, sizeof q, why.c_str()));
        }
    }
    struct Job {
        const gfx::PgoWitness* witness;
        const ShippedStage* stage;
        const gfx::GraphicsPipelineDesc* state;
    };
    std::vector<Job> jobs;
    size_t matched = 0;
    for (const auto& w : rows) {
        const auto stage = shipped.find({w.compute, w.stage_hash});
        if (stage == shipped.end())
            continue;
        if (w.compute)
            jobs.push_back({&w, stage->second, nullptr});
        else {
            const auto it = captured.pixel.find(w.stage_hash);
            if (it == captured.pixel.end())
                continue;
            for (const auto& state : it->second)
                jobs.push_back({&w, stage->second, &state});
        }
        ++matched;
    }
    gfx::D3D12XboxCreateDeviceParams params{};
    void* dev = nullptr;
    gfx::host_D3D12XboxCreateDevice(nullptr, &params, nullptr, &dev);
    if (!dev)
        return 2;
    std::atomic<size_t> next{0}, warm{0}, built{0}, skipped_override{0}, failed{0};
    auto work = [&] {
        for (size_t i; (i = next.fetch_add(1)) < jobs.size();) {
            const auto& [w, stage, state] = jobs[i];
            const auto bytes = shipped_container(rpf, *stage);
            gfx::ShaderProgramRef ref{bytes.data(), bytes.size(), stage->hash};
            gfx::GraphicsPipelineDesc desc;
            if (state) {
                desc = *state;
                desc.ps = ref;
                gfx::map_graphics_pipeline_desc(desc, 0);
            }
            switch (gfx::prebuild_pgo_variant(dev, *w, ref, state ? &desc : nullptr, stage->name)) {
            case gfx::PgoPrebuildResult::already_warm:
                ++warm;
                break;
            case gfx::PgoPrebuildResult::built:
                ++built;
                break;
            case gfx::PgoPrebuildResult::skipped_override:
                ++skipped_override;
                break;
            case gfx::PgoPrebuildResult::failed: {
                char q[128];
                DIAG(shipped_pgo_error, "why=variant_build_failed stage=%s hash=%016llx name=%s",
                     w->compute ? "CS" : "FS", (unsigned long long)stage->hash,
                     diag::quote(q, sizeof q, stage->name.c_str()));
                ++failed;
                break;
            }
            }
        }
    };
    threads = std::max<size_t>(1, std::min<size_t>(threads, jobs.size()));
    std::vector<std::thread> pool;
    for (unsigned i = 1; i < threads; ++i)
        pool.emplace_back(work);
    work();
    for (auto& t : pool)
        t.join();
    const bool raw_access_chains = gfx::active_device()->raw_access_chains_enabled();
    using Release = uint32_t(__attribute__((ms_abi))*)(void*);
    reinterpret_cast<Release>((*static_cast<void***>(dev))[2])(dev);
    gfx::stop();
    std::printf(
        "[prebuild-pgo] witnesses=%zu matched=%zu unmatched=%zu already_warm=%zu built=%zu skipped_override=%zu "
        "failed=%zu%s in %.1fs on %u threads\n",
        rows.size(), matched, rows.size() - matched, warm.load(), built.load(), skipped_override.load(), failed.load(),
        raw_access_chains ? " raw_access_chains=1" : "",
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), threads);
    std::fflush(stdout);
    return failed || (matched == 0 && !rows.empty()) ? 1 : 0;
}

StatePlan plan_states(const std::filesystem::path& rpf, const ShippedList& L, const CapturedState& captured) {
    StatePlan p;
    for (const ShippedStage& st : L.stages) {
        if (st.kind == StageKind::compute) {
            ++p.builds;
            continue;
        }
        if (st.kind != StageKind::pixel) {
            const auto it = captured.raster.find(st.hash);
            size_t added = 0;
            if (it != captured.raster.end())
                for (uint8_t f : it->second)
                    added += std::find(st.raster.begin(), st.raster.end(), f) == st.raster.end();
            p.pre_captured += captured.pre.count(st.hash);
            p.pre_guessed += !captured.pre.count(st.hash);
            p.pre_raster_added += added != 0;
            p.builds += 1 + st.raster.size() + added;
            continue;
        }
        const auto it = captured.pixel.find(st.hash);
        if (it == captured.pixel.end() || st.partners.empty()) {
            ++p.pixel_guessed;
            ++p.builds;
            continue;
        }
        ++p.pixel_captured;
        p.pixel_builds += it->second.size();
        p.builds += it->second.size();
        // The guessed key depends only on the pixel program (its outputs); any partner serves to describe it.
        const std::vector<uint8_t> c = shipped_container(rpf, st),
                                   pc = shipped_container(rpf, L.stages[st.partners[0]]);
        if (c.empty() || pc.empty())
            continue;
        const StageKind pk = L.stages[st.partners[0]].kind;
        const auto guess = fs_key(stage_desc(nullptr, pk, pc, L.stages[st.partners[0]].hash, &c, st.hash));
        bool right = false;
        for (const gfx::GraphicsPipelineDesc& v : it->second)
            right |= fs_key(stage_desc(nullptr, pk, pc, L.stages[st.partners[0]].hash, &c, st.hash, 0, &v)) == guess;
        p.pixel_changed += !right;
    }
    return p;
}

StatePlan plan_states_fast(const ShippedList& L, const CapturedState& captured) {
    StatePlan p;
    for (const ShippedStage& st : L.stages) {
        if (st.kind == StageKind::compute) {
            ++p.builds;
            continue;
        }
        if (st.kind != StageKind::pixel) {
            const auto it = captured.raster.find(st.hash);
            size_t added = 0;
            if (it != captured.raster.end())
                for (uint8_t f : it->second)
                    added += std::find(st.raster.begin(), st.raster.end(), f) == st.raster.end();
            p.pre_captured += captured.pre.count(st.hash);
            p.pre_guessed += !captured.pre.count(st.hash);
            p.pre_raster_added += added != 0;
            p.builds += 1 + st.raster.size() + added;
            continue;
        }
        const auto it = captured.pixel.find(st.hash);
        if (it == captured.pixel.end() || it->second.empty()) {
            ++p.pixel_guessed;
            ++p.builds;
            continue;
        }
        ++p.pixel_captured;
        p.pixel_builds += it->second.size();
        p.builds += it->second.size();
    }
    return p;
}

ShippedFillWaves schedule_shipped_stages_waves(const ShippedList& L, const std::vector<uint32_t>& which,
                                               const CapturedState* captured,
                                               const std::function<gfx::OverrideScheduleHint(uint64_t)>& override_hint,
                                               bool prebuild_qsm) {
    struct Entry {
        uint32_t stage = 0;
        uint8_t kind = 0;
        uint64_t spirv_id = 0;
        uint64_t weight = 0;
    };
    std::vector<Entry> items;
    items.reserve(which.size());
    for (uint32_t s : which) {
        if (s >= L.stages.size())
            continue;
        const ShippedStage& st = L.stages[s];
        const gfx::OverrideScheduleHint hint = override_hint ? override_hint(st.hash) : gfx::OverrideScheduleHint{};
        size_t mult = 1;
        if (st.kind == StageKind::vertex || st.kind == StageKind::mesh) {
            size_t extra = st.raster.size();
            if (captured) {
                if (const auto it = captured->raster.find(st.hash); it != captured->raster.end()) {
                    for (uint8_t f : it->second)
                        if (std::find(st.raster.begin(), st.raster.end(), f) == st.raster.end())
                            ++extra;
                }
            }
            mult = 1 + extra;
        } else if (st.kind == StageKind::pixel) {
            size_t states = 1;
            if (captured) {
                if (const auto it = captured->pixel.find(st.hash); it != captured->pixel.end() && !it->second.empty())
                    states = it->second.size();
            }
            mult = states * (prebuild_qsm ? 2u : 1u);
        }
        const uint64_t base_bytes = hint.spirv_usize ? uint64_t(hint.spirv_usize) : uint64_t(st.size);
        items.push_back({s, uint8_t(st.kind), hint.spirv_id, base_bytes * uint64_t(mult)});
    }
    std::sort(items.begin(), items.end(), [](const Entry& a, const Entry& b) {
        if (a.weight != b.weight)
            return a.weight > b.weight;
        return a.stage < b.stage;
    });
    struct GroupKey {
        uint8_t kind = 0;
        uint64_t spirv_id = 0;
        bool operator==(const GroupKey&) const = default;
    };
    struct GroupKeyHash {
        size_t operator()(const GroupKey& k) const noexcept {
            return size_t(k.spirv_id ^ (uint64_t(k.kind) * 0x9e3779b97f4a7c15ull));
        }
    };
    std::unordered_map<GroupKey, size_t, GroupKeyHash> leaders;
    leaders.reserve(items.size());
    ShippedFillWaves waves;
    waves.wave1.reserve(items.size());
    for (const Entry& e : items) {
        if (e.spirv_id) {
            auto [it, first] = leaders.emplace(GroupKey{e.kind, e.spirv_id}, waves.wave1.size());
            if (!first) {
                waves.followers[it->second].push_back(waves.wave2.size());
                waves.wave2.push_back(e.stage);
                continue;
            }
        }
        waves.wave1.push_back(e.stage);
    }
    return waves;
}

static void run_fill_workers(unsigned threads, size_t count, const auto& work) {
    if (!count)
        return;
    const size_t n = std::min<size_t>(std::max(1u, threads), count);
    std::vector<std::thread> pool;
    pool.reserve(n - 1);
    for (size_t t = 1; t < n; ++t)
        pool.emplace_back(work);
    work();
    for (auto& t : pool)
        t.join();
}

void run_shipped_waves(const ShippedFillWaves& waves, unsigned threads, const std::function<void(uint32_t)>& build) {
    // One slow compile needn't stall unrelated groups. Dispatch every leader first, then take the
    // highest-weight ready follower. Even a failed leader releases its group: each stage still probes
    // the store and builds its own missing variants under the usual driver admission rules.
    std::atomic<size_t> next{0};
    std::mutex mu;
    std::condition_variable cv;
    std::priority_queue<size_t, std::vector<size_t>, std::greater<>> ready;
    size_t pending = waves.followers.size();
    run_fill_workers(threads, waves.wave1.size() + waves.wave2.size(), [&] {
        for (size_t k; (k = next.fetch_add(1)) < waves.wave1.size();) {
            build(waves.wave1[k]);
            if (waves.wave2.empty())
                continue;
            if (const auto it = waves.followers.find(k); it != waves.followers.end()) {
                {
                    std::lock_guard lock(mu);
                    for (size_t f : it->second)
                        ready.push(f);
                    --pending;
                }
                cv.notify_all();
            }
        }
        if (waves.wave2.empty())
            return;
        for (;;) {
            std::unique_lock lock(mu);
            {
                const gfx::prepare_stats::Scope timed(gfx::prepare_stats::Bucket::sched_wait);
                cv.wait(lock, [&] { return !ready.empty() || !pending; });
            }
            if (ready.empty())
                return;
            const size_t f = ready.top();
            ready.pop();
            lock.unlock();
            build(waves.wave2[f]);
        }
    });
}

const char* fill_status_name(FillStatus s) {
    static const char* const names[] = {"not_asked", "built", "no_translation", "failed", "compile_limit"};
    return names[size_t(s)];
}

uint64_t peak_rss_mib() {
    return os::peak_resident_bytes() >> 20;
}

void* program_root_signature(void* dev, const void* container, size_t bytes, std::string& why) {
    const auto* d = static_cast<const uint8_t*>(container);
    gfx::RootLayout layout;
    bool found = false;
    for (uint32_t k = 0, parts = bytes >= 32 ? u32(d + 28) : 0; k < parts && 32 + 4 * k + 4 <= bytes; ++k) {
        const uint32_t off = u32(d + 32 + 4 * k);
        if (off + 8 > bytes || std::memcmp(d + off, "PRIV", 4) != 0)
            continue;
        const uint32_t size = u32(d + off + 4);
        if (off + 8 + uint64_t(size) > bytes || !gfx::decode_priv_part_root_signature(d + off + 8, size, layout)) {
            why = "its PRIV part does not decode";
            return nullptr;
        }
        found = true;
    }
    if (!found) {
        why = "it has no PRIV part";
        return nullptr;
    }
    static std::mutex m;
    static std::map<std::pair<void*, uint32_t>, void*> made; // per device, by the game's key
    std::lock_guard lock(m);
    const auto key = std::pair{dev, layout.console_cache_key};
    if (const auto it = made.find(key); it != made.end())
        return it->second;
    std::vector<uint8_t> blob;
    if (!gfx::serialize_root_layout_dxbc(layout, blob)) {
        why = "its PRIV layout does not serialize to RTS0";
        return nullptr;
    }
    void* rs = nullptr;
    using Create = int32_t(__attribute__((ms_abi))*)(void*, uint32_t, const void*, uint64_t, const void*, void**);
    const int32_t hr =
        reinterpret_cast<Create>((*static_cast<void***>(dev))[16])(dev, 1, blob.data(), blob.size(), nullptr, &rs);
    if (hr < 0 || !rs) {
        char buf[96];
        std::snprintf(buf, sizeof buf, "device slot 16 failed (hr=0x%08x, root=%p)", static_cast<unsigned>(hr), rs);
        why = buf;
        return nullptr;
    }
    made.emplace(key, rs);
    return rs;
}

std::vector<uint32_t> slice_across_sizes(const ShippedList& L, size_t n) {
    std::vector<uint32_t> all(L.stages.size());
    for (uint32_t i = 0; i < all.size(); ++i)
        all[i] = i;
    if (!n || n >= all.size())
        return all;
    std::vector<uint32_t> by_size = all;
    std::stable_sort(by_size.begin(), by_size.end(),
                     [&](uint32_t a, uint32_t b) { return L.stages[a].size < L.stages[b].size; });
    std::vector<uint32_t> out;
    for (size_t k = 0; k < n; ++k)
        out.push_back(by_size[k * (by_size.size() - 1) / (n - 1 ? n - 1 : 1)]);
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

FillResult fill_shipped(void* dev, const std::filesystem::path& rpf, const ShippedList& L,
                        const std::vector<uint32_t>& which, const FillOptions& o) {
    FillResult R;
    if (o.prior && o.prior->size() == L.stages.size())
        R.outcome = *o.prior;
    else
        R.outcome.resize(L.stages.size());
    const auto t0 = std::chrono::steady_clock::now();
    ps::start();
    size_t prov0[2] = {};
    uint64_t prov_before[4] = {};
    translation_cache_stats_for_test(prov0[0], prov0[1], prov_before[0], prov_before[1], prov_before[2], prov_before[3]);
    // per stage, each written only by the worker that builds it
    std::vector<uint32_t> stage_us(L.stages.size(), 0);
    std::vector<double> stage_end(L.stages.size(), 0.0);
    std::vector<uint8_t> stage_warm(L.stages.size(), 0);
    std::atomic<int> busy{0};
    VariantClock v_cs{"cs"}, v_pre{"pre"}, v_ps{"ps"}, v_qsm{"ps_qsm"}, v_dual{"ps_dual"}, v_dual_qsm{"ps_dual_qsm"};
    gfx::VkDeviceContext* ctx = gfx::active_device();
    R.store = ctx && ctx->binary_store();
    const bool prebuild_qsm = ctx && ctx->supports_gpl() && ctx->binary_store();
    const bool offline_store = ctx && ctx->binary_store() && !gfx::runtime_config().prewarm_used_pipelines;
    const bool direct_fs_prebuild = offline_store && ctx->supports_gpl();
    const gfx::GplStats before = gfx::device_gpl_stats(dev);
    std::mutex mu; // the outcomes and `done`
    std::atomic<size_t> finished{0};
    auto refusal = [&](uint64_t h) { return o.refusal_of ? o.refusal_of(h) : std::string(); };
    auto finish = [&](uint32_t s, StageOutcome out) {
        std::lock_guard lock(mu);
        R.outcome[s] = out;
        ++finished;
        if (o.done)
            o.done(s, R.outcome[s]);
    };
    auto settle = [&](uint32_t s, const gfx::PrebuildResult& res, std::chrono::steady_clock::time_point start) {
        StageOutcome out;
        out.us = uint32_t(
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count());
        if (res.built)
            out.status = FillStatus::built;
        else if (std::string why = refusal(L.stages[s].hash); !why.empty())
            out = {FillStatus::no_translation, out.us, why};
        else
            out = {FillStatus::failed, out.us, res.why};
        return out;
    };
    const os::Fd rpf_fd = os::open_read(rpf);
    struct CloseFd {
        os::Fd fd;
        ~CloseFd() {
            if (fd != os::kNoFd)
                os::close(fd);
        }
    } rpf_guard{rpf_fd};
    auto container = [&](uint32_t s, StageOutcome& bad) {
        const ps::Scope timed(ps::Bucket::container);
        std::vector<uint8_t> c =
            rpf_fd != os::kNoFd ? shipped_container(rpf_fd, L.stages[s]) : shipped_container(rpf, L.stages[s]);
        if (c.empty())
            bad = {FillStatus::failed, 0, "its record no longer reads as it did when listed"};
        return c;
    };
    auto is_stage_warm = [&](uint32_t s, std::chrono::steady_clock::time_point start, StageOutcome& out) -> bool {
        if (!offline_store)
            return false;
        const ps::Scope timed(ps::Bucket::warm_check);
        const ShippedStage& st = L.stages[s];
        auto elapsed_us = [&]() {
            return uint32_t(
                std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start)
                    .count());
        };
        if (st.kind == StageKind::compute) {
            if (!gfx::check_compute_stage_warm(dev, st.hash, st.size))
                return false;
            out = {FillStatus::built, elapsed_us(), {}};
            return true;
        }
        if (!direct_fs_prebuild)
            return false;
        if (st.kind != StageKind::pixel) {
            std::vector<uint8_t> raster = st.raster;
            if (o.captured)
                if (const auto it = o.captured->raster.find(st.hash); it != o.captured->raster.end())
                    for (uint8_t f : it->second)
                        if (std::find(raster.begin(), raster.end(), f) == raster.end())
                            raster.push_back(f);
            std::vector<gfx::GraphicsPipelineDesc> descs;
            descs.reserve(1 + raster.size());
            descs.push_back(metadata_pr_desc(st.kind, st.hash, st.size, 0));
            for (uint8_t f : raster)
                descs.push_back(metadata_pr_desc(st.kind, st.hash, st.size, f));
            if (!gfx::check_pr_stages_warm(dev, descs))
                return false;
            out = {FillStatus::built, elapsed_us(),
                   (o.captured && o.captured->pre.count(st.hash)) ? std::string() : std::string(kGuessed)};
            return true;
        }
        if (!refusal(st.hash).empty() || !st.ps_osg_known)
            return false;
        const std::vector<gfx::GraphicsPipelineDesc>* states = nullptr;
        if (o.captured)
            if (const auto it = o.captured->pixel.find(st.hash); it != o.captured->pixel.end() && !it->second.empty())
                states = &it->second;
        std::vector<gfx::GraphicsPipelineDesc> descs;
        std::vector<std::pair<uint64_t, uint64_t>> dual_seen;
        if (states) {
            descs.reserve(states->size() * (st.ps_can_dual_src ? 2u : 1u));
            for (const gfx::GraphicsPipelineDesc& st_desc : *states) {
                gfx::GraphicsPipelineDesc d = metadata_ps_desc(st, &st_desc);
                if (st.ps_can_dual_src && is_dual_src_blend(d))
                    dual_seen.push_back(fs_key(d));
                descs.push_back(std::move(d));
            }
            if (st.ps_can_dual_src) {
                for (const gfx::GraphicsPipelineDesc& st_desc : *states) {
                    const gfx::GraphicsPipelineDesc d = metadata_ps_desc(st, &st_desc);
                    if (is_dual_src_blend(d))
                        continue;
                    gfx::GraphicsPipelineDesc dual_d = make_dual_src_variant(d, /*has_captured_state=*/true);
                    const auto dk = fs_key(dual_d);
                    if (std::find(dual_seen.begin(), dual_seen.end(), dk) != dual_seen.end())
                        continue;
                    dual_seen.push_back(dk);
                    descs.push_back(std::move(dual_d));
                }
            }
        } else {
            gfx::GraphicsPipelineDesc d = metadata_ps_desc(st, nullptr);
            descs.push_back(d);
            if (st.ps_can_dual_src && !is_dual_src_blend(d))
                descs.push_back(make_dual_src_variant(d, /*has_captured_state=*/false));
        }
        if (!gfx::check_fs_stages_warm(dev, descs, prebuild_qsm))
            return false;
        out = {FillStatus::built, elapsed_us(), states ? std::string() : std::string(kGuessed)};
        return true;
    };
    auto build_stage = [&](uint32_t s) {
        gfx::memory::ScopedCompileTicket ticket(o.timeout_report_fd != os::kNoFd
                                                    ? gfx::memory::CompileTicket{o.timeout_report_fd, s}
                                                    : gfx::memory::CompileTicket{});
        const ShippedStage& st = L.stages[s];
        const auto start = std::chrono::steady_clock::now();
        StageOutcome warm_out;
        if (is_stage_warm(s, start, warm_out)) {
            stage_warm[s] = 1;
            return finish(s, warm_out);
        }
        StageOutcome bad;
        const std::vector<uint8_t> c = container(s, bad);
        if (c.empty())
            return finish(s, bad);
        if (st.kind != StageKind::pixel) {
            std::string why;
            void* root = ps::timed(ps::Bucket::root_sig, [&] { return program_root_signature(dev, c.data(), c.size(), why); });
            if (!root) {
                char qname[256], qwhy[256];
                DIAG(shipped_root_signature_failed, "stage=%u kind=%s name=%s hash=0x%016llx why=%s", s,
                     stage_kind_name(st.kind), diag::quote(qname, sizeof qname, st.name.c_str()),
                     static_cast<unsigned long long>(st.hash), diag::quote(qwhy, sizeof qwhy, why.c_str()));
                const uint32_t elapsed = uint32_t(
                    std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start)
                        .count());
                return finish(s, {FillStatus::failed, elapsed, "root signature: " + why});
            }
            if (st.kind == StageKind::compute) {
                gfx::D3D12ComputePipelineStateDesc d{};
                d.root_signature = root;
                d.cs = {c.data(), c.size()};
                gfx::ComputePipelineDesc cd;
                gfx::decode_compute_pipeline_desc(d, cd, 0);
                cd.raw_root_signature = root;
                return finish(s, settle(s, v_cs([&] { return gfx::prebuild_compute_pipeline(dev, cd, st.name); }), start));
            }
            // the defaults, then each other raster flag set the cache or the game uses it under: built only when all
            // are
            std::vector<uint8_t> raster = st.raster;
            if (o.captured)
                if (const auto it = o.captured->raster.find(st.hash); it != o.captured->raster.end())
                    for (uint8_t f : it->second)
                        if (std::find(raster.begin(), raster.end(), f) == raster.end())
                            raster.push_back(f);
            StageOutcome out = settle(s, v_pre([&] {
                                          return gfx::prebuild_graphics_pipeline(
                                              dev, stage_desc(root, st.kind, c, st.hash, nullptr, 0), st.name,
                                              /*allow_prune=*/false);
                                      }),
                                      start);
            for (size_t k = 0; k < raster.size() && out.status == FillStatus::built; ++k)
                out = settle(s, v_pre([&] {
                                 return gfx::prebuild_graphics_pipeline(
                                     dev, stage_desc(root, st.kind, c, st.hash, nullptr, 0, raster[k]), st.name,
                                     /*allow_prune=*/false);
                             }),
                             start);
            if (out.status == FillStatus::built && !(o.captured && o.captured->pre.count(st.hash)))
                out.detail = kGuessed;
            return finish(s, out);
        }
        // A pixel program: on offline GPL binary-store builds, build directly with a PS-only GraphicsPipelineDesc
        // (zero partner VS/MS lookup, inflate, PRIV parse, or PR build). Otherwise fall back to pairing with a partner.
        if (std::string own = refusal(st.hash); !own.empty())
            return finish(s, {FillStatus::no_translation, 0, own});
        // One build per state the game draws it with; the defaults when the capture does not name it.
        const std::vector<gfx::GraphicsPipelineDesc>* states = nullptr;
        if (o.captured)
            if (const auto it = o.captured->pixel.find(st.hash); it != o.captured->pixel.end())
                states = &it->second;
        bool rt0_is_float = true;
        const bool can_dual_src = (pixel_sv_target_mask(c, rt0_is_float) == 0x3u) && rt0_is_float;
        if (direct_fs_prebuild) {
            auto build_direct = [&](const gfx::GraphicsPipelineDesc* state) {
                const gfx::GraphicsPipelineDesc d = pixel_only_stage_desc(c, st.hash, state);
                // the quad-sample-mask sibling from the same front end, when it is built next and not in the store
                const QsmPairScope pair(prebuild_qsm && !gfx::quad_sample_mask_fs_stored(dev, d));
                StageOutcome r = settle(
                    s, v_ps([&] { return gfx::prebuild_graphics_pipeline(dev, d, st.name, /*allow_prune=*/false); }),
                    start);
                if (r.status == FillStatus::built && prebuild_qsm) {
                    const StageOutcome qr =
                        settle(s, v_qsm([&] { return gfx::prebuild_quad_sample_mask_fs(dev, d, st.name); }), start);
                    if (qr.status != FillStatus::built)
                        return qr;
                }
                return r;
            };
            StageOutcome out = build_direct(states ? &states->front() : nullptr);
            for (size_t k = 1; states && k < states->size() && out.status == FillStatus::built; ++k)
                out = build_direct(&(*states)[k]);
            if (out.status == FillStatus::built && can_dual_src) {
                std::vector<std::pair<uint64_t, uint64_t>> dual_seen;
                auto try_dual_direct = [&](const gfx::GraphicsPipelineDesc* state) {
                    const gfx::GraphicsPipelineDesc d = pixel_only_stage_desc(c, st.hash, state);
                    if (is_dual_src_blend(d))
                        return;
                    const gfx::GraphicsPipelineDesc dual_d = make_dual_src_variant(d, state != nullptr);
                    const auto dk = fs_key(dual_d);
                    if (std::find(dual_seen.begin(), dual_seen.end(), dk) != dual_seen.end())
                        return;
                    dual_seen.push_back(dk);
                    const QsmPairScope pair(prebuild_qsm && !gfx::quad_sample_mask_fs_stored(dev, dual_d));
                    const gfx::PrebuildResult dr = v_dual(
                        [&] { return gfx::prebuild_graphics_pipeline(dev, dual_d, st.name, /*allow_prune=*/false); });
                    if (dr.built && prebuild_qsm)
                        (void)v_dual_qsm([&] { return gfx::prebuild_quad_sample_mask_fs(dev, dual_d, st.name); });
                };
                if (states) {
                    for (const gfx::GraphicsPipelineDesc& st_desc : *states) {
                        const gfx::GraphicsPipelineDesc d = pixel_only_stage_desc(c, st.hash, &st_desc);
                        if (is_dual_src_blend(d))
                            dual_seen.push_back(fs_key(d));
                    }
                    for (const gfx::GraphicsPipelineDesc& st_desc : *states)
                        try_dual_direct(&st_desc);
                } else {
                    try_dual_direct(nullptr);
                }
            }
            if (out.status == FillStatus::built && !states)
                out.detail = kGuessed;
            return finish(s, out);
        }
        std::vector<uint32_t> order;
        {
            std::lock_guard lock(mu);
            for (uint32_t p : st.partners)
                if (R.outcome[p].status == FillStatus::built)
                    order.push_back(p);
            for (uint32_t p : st.partners)
                if (R.outcome[p].status == FillStatus::not_asked)
                    order.push_back(p);
        }
        StageOutcome out{FillStatus::failed, 0,
                         "none of its " + std::to_string(st.partners.size()) +
                             " vertex or mesh partners in the cache has a translation on this device"};
        for (uint32_t p : order) {
            if (!refusal(L.stages[p].hash).empty())
                continue;
            StageOutcome pbad;
            const std::vector<uint8_t> pc = container(p, pbad);
            if (pc.empty())
                continue;
            std::string pwhy;
            void* proot = ps::timed(ps::Bucket::root_sig, [&] { // the set's first program's
                return program_root_signature(dev, pc.data(), pc.size(), pwhy);
            });
            if (!proot) {
                char qname[256], qpartner[256], qwhy[256];
                DIAG(shipped_root_signature_failed, "stage=%u kind=%s name=%s hash=0x%016llx partner=%s why=%s", s,
                     stage_kind_name(st.kind), diag::quote(qname, sizeof qname, st.name.c_str()),
                     static_cast<unsigned long long>(st.hash),
                     diag::quote(qpartner, sizeof qpartner, L.stages[p].name.c_str()),
                     diag::quote(qwhy, sizeof qwhy, pwhy.c_str()));
                out.detail = "partner " + L.stages[p].name + " root signature: " + pwhy;
                continue;
            }
            auto build = [&](const gfx::GraphicsPipelineDesc* state) {
                const gfx::GraphicsPipelineDesc d =
                    stage_desc(proot, L.stages[p].kind, pc, L.stages[p].hash, &c, st.hash, 0, state);
                const QsmPairScope pair(prebuild_qsm && !gfx::quad_sample_mask_fs_stored(dev, d));
                StageOutcome r = settle(
                    s, v_ps([&] { return gfx::prebuild_graphics_pipeline(dev, d, st.name, /*allow_prune=*/false); }),
                    start);
                if (r.status == FillStatus::built && prebuild_qsm) {
                    const StageOutcome qr =
                        settle(s, v_qsm([&] { return gfx::prebuild_quad_sample_mask_fs(dev, d, st.name); }), start);
                    if (qr.status != FillStatus::built)
                        return qr;
                }
                return r;
            };
            out = build(states ? &states->front() : nullptr);
            if (out.status != FillStatus::failed) {
                for (size_t k = 1; states && k < states->size() && out.status == FillStatus::built; ++k)
                    out = build(&(*states)[k]);
                if (out.status == FillStatus::built && can_dual_src) {
                    // Best-effort warming of dual-source-blended FS + QSM FS for 2-RT pixel shaders (deduped by FsKey).
                    std::vector<std::pair<uint64_t, uint64_t>> dual_seen;
                    auto try_dual_for = [&](const gfx::GraphicsPipelineDesc* state) {
                        const gfx::GraphicsPipelineDesc d =
                            stage_desc(proot, L.stages[p].kind, pc, L.stages[p].hash, &c, st.hash, 0, state);
                        if (is_dual_src_blend(d))
                            return;
                        const gfx::GraphicsPipelineDesc dual_d = make_dual_src_variant(d, state != nullptr);
                        const auto dk = fs_key(dual_d);
                        if (std::find(dual_seen.begin(), dual_seen.end(), dk) != dual_seen.end())
                            return;
                        dual_seen.push_back(dk);
                        const gfx::PrebuildResult dr = v_dual(
                            [&] { return gfx::prebuild_graphics_pipeline(dev, dual_d, st.name, /*allow_prune=*/false); });
                        if (dr.built && prebuild_qsm)
                            (void)v_dual_qsm([&] { return gfx::prebuild_quad_sample_mask_fs(dev, dual_d, st.name); });
                    };
                    if (states) {
                        for (const gfx::GraphicsPipelineDesc& st_desc : *states) {
                            const gfx::GraphicsPipelineDesc d =
                                stage_desc(proot, L.stages[p].kind, pc, L.stages[p].hash, &c, st.hash, 0, &st_desc);
                            if (is_dual_src_blend(d))
                                dual_seen.push_back(fs_key(d));
                        }
                        for (const gfx::GraphicsPipelineDesc& st_desc : *states)
                            try_dual_for(&st_desc);
                    } else {
                        try_dual_for(nullptr);
                    }
                }
                if (out.status == FillStatus::built && !states)
                    out.detail = kGuessed;
                break;
            }
            if (const std::string pw = refusal(L.stages[p].hash); !pw.empty())
                out.detail = "none of its " + std::to_string(st.partners.size()) +
                             " vertex or mesh partners in the cache has a translation on this device; " +
                             L.stages[p].name + ": " + pw;
            else
                break;
        }
        finish(s, out);
    };
    // Each stage timed whole (stage_other is what its buckets leave), counted busy while it runs.
    auto build_one = [&](uint32_t s) {
        busy.fetch_add(1, std::memory_order_relaxed);
        const auto start = std::chrono::steady_clock::now();
        {
            const ps::Scope timed(ps::Bucket::stage_other);
            build_stage(s);
        }
        const auto end = std::chrono::steady_clock::now();
        stage_us[s] = uint32_t(std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());
        stage_end[s] = std::chrono::duration<double>(end - t0).count();
        busy.fetch_sub(1, std::memory_order_relaxed);
    };
    // A line every 10 s, so a stall is seen, not waited out; busy workers sampled each second.
    double busy_sum = 0, tail_from = -1;
    uint64_t busy_samples = 0;
    std::mutex watch_mu;
    std::condition_variable watch_cv;
    bool stop = false;
    std::thread watch([&] {
        std::unique_lock lk(watch_mu);
        for (unsigned tick = 1; !watch_cv.wait_for(lk, std::chrono::seconds(1), [&] { return stop; }); ++tick) {
            const double now_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const int b = busy.load(std::memory_order_relaxed);
            busy_sum += b;
            ++busy_samples;
            if (tail_from < 0 && finished.load() > 0 && 2 * size_t(b) < std::min<size_t>(o.threads, which.size()))
                tail_from = now_s;
            else if (2 * size_t(b) >= std::min<size_t>(o.threads, which.size()))
                tail_from = -1;
            if (tick % 10 == 0 && o.progress)
                o.progress(finished.load(), which.size(), now_s);
        }
    });
    if (direct_fs_prebuild) {
        // Offline GPL stages don't need a partner. Only stages sharing a SPIR-V payload wait on their leader.
        const auto hint_fn =
            o.override_hint ? o.override_hint : std::function<gfx::OverrideScheduleHint(uint64_t)>([](uint64_t h) {
                return gfx::runtime_config().vk.diag.override_schedule_hint(h);
            });
        const ShippedFillWaves waves = schedule_shipped_stages_waves(L, which, o.captured, hint_fn, prebuild_qsm);
        run_shipped_waves(waves, o.threads, build_one);
    } else {
        // Non-direct fallback (live/test device or non-GPL): compute, vertex and mesh first, then pixel programs.
        auto run_batch = [&](const std::vector<uint32_t>& batch) {
            std::atomic<size_t> next{0};
            run_fill_workers(o.threads, batch.size(), [&] {
                for (size_t k; (k = next.fetch_add(1)) < batch.size();)
                    build_one(batch[k]);
            });
        };
        const ShippedFillSchedule sched = schedule_shipped_stages_lpt(L, which);
        run_batch(sched.pre_and_compute);
        run_batch(sched.pixel);
    }
    {
        std::lock_guard lk(watch_mu);
        stop = true;
    }
    watch_cv.notify_all();
    watch.join();
    for (uint32_t s : which)
        ++R.counts[size_t(L.stages[s].kind)][size_t(R.outcome[s].status)];
    const gfx::GplStats after = gfx::device_gpl_stats(dev);
    R.compiled = after.binary_misses - before.binary_misses;
    R.restored = after.binary_hits - before.binary_hits;
    R.transcoded = after.binary_nvdict_transcoded - before.binary_nvdict_transcoded;
    R.unhandled = after.binary_nvdict_unhandled - before.binary_nvdict_unhandled;
    R.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    R.peak_rss_mib = peak_rss_mib();
    ps::stop();
    ps::Summary sum;
    sum.wall_s = R.seconds;
    sum.workers = unsigned(std::min<size_t>(std::max(1u, o.threads), std::max<size_t>(1, which.size())));
    sum.peak_rss_mib = R.peak_rss_mib;
    sum.totals = ps::snapshot();
    {
        size_t e = 0, b = 0;
        uint64_t after[4] = {};
        translation_cache_stats_for_test(e, b, after[0], after[1], after[2], after[3]);
        sum.provider_hits = after[0] - prov_before[0];
        sum.provider_misses = after[1] - prov_before[1];
        sum.provider_coalesced = after[2] - prov_before[2];
        sum.provider_evictions = after[3] - prov_before[3];
    }
    sum.busy_avg = busy_samples ? busy_sum / double(busy_samples) : 0.0;
    sum.busy_tail_s = tail_from < 0 ? 0.0 : std::max(0.0, R.seconds - tail_from);
    for (StageKind k : {StageKind::compute, StageKind::vertex, StageKind::mesh, StageKind::pixel})
        sum.kinds.push_back({stage_kind_name(k)});
    std::vector<ps::StageTime> times;
    times.reserve(which.size());
    for (uint32_t s : which) {
        ps::KindTime& k = sum.kinds[size_t(L.stages[s].kind)];
        ++k.stages;
        k.warm += stage_warm[s];
        k.us += stage_us[s];
        k.max_us = std::max<uint64_t>(k.max_us, stage_us[s]);
        times.push_back({L.stages[s].hash, stage_kind_name(L.stages[s].kind), stage_us[s], stage_end[s]});
    }
    for (VariantClock* v : {&v_cs, &v_pre, &v_ps, &v_qsm, &v_dual, &v_dual_qsm})
        sum.variants.push_back({v->name, v->builds.load(), v->us.load()});
    const size_t n = std::min<size_t>(10, times.size());
    std::partial_sort(times.begin(), times.begin() + n, times.end(),
                      [](const ps::StageTime& a, const ps::StageTime& b) { return a.end_s > b.end_s; });
    sum.last.assign(times.begin(), times.begin() + n);
    std::reverse(sum.last.begin(), sum.last.end());
    std::partial_sort(times.begin(), times.begin() + n, times.end(),
                      [](const ps::StageTime& a, const ps::StageTime& b) { return a.us > b.us; });
    sum.longest.assign(times.begin(), times.begin() + n);
    R.timing = ps::format_summary(sum);
    return R;
}

bool append_shipped_record_line(const std::filesystem::path& record_path, const std::string& line) {
    const std::string rec_str = record_path.string();
    FILE* out = std::fopen(rec_str.c_str(), "r+b");
    if (!out)
        out = std::fopen(rec_str.c_str(), "w+b");
    if (!out)
        return false;
    bool ok = std::fseek(out, 0, SEEK_END) == 0;
    long end = ok ? std::ftell(out) : -1;
    if (end < 0)
        ok = false;
    // Drop any incomplete trailing line left if a worker was terminated mid-write.
    while (ok && end > 0) {
        ok = std::fseek(out, end - 1, SEEK_SET) == 0;
        if (!ok || std::fgetc(out) == '\n')
            break;
        --end;
    }
    if (ok)
        ok = os::truncate_fd(os::fd_of(out), end) == 0 && std::fseek(out, long(end), SEEK_SET) == 0;
    if (ok)
        ok = std::fwrite(line.data(), 1, line.size(), out) == line.size();
    return std::fclose(out) == 0 && ok;
}

} // namespace host::app
