// The translator as the graphics layer's translation provider (translation.h).
// Keeps only translator input/output semantics, dual-translation wiring, override validation, and provider version
// identity so HOST_TRANSLATOR_DIGEST moves only when translated SPIR-V or metadata changes (LRU caching, coalescing,
// refusal logging, and test hooks live in translation_cache.cpp).

#include "translation.h"
#include "translation_internal.h"
#include "translation_kill_fences.h"

#include "build_stamp.h"
#include "rt_local_shadows_resolve.h"
#include "runlog.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <span>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "gfx/d3d12_xs.h"
#include "gfx/shader_overrides.h"
#include "gfx/subgroup_32.h"
#include "gfx/translation_provider.h"
#ifdef HOST_WITH_TRANSLATOR
#include "xlat/translator.h"
// The translator's own reading of a program, for the operations a refused program lacks (as `xlat translate` lists
// them, tools/xlat.cpp).
#include "container.h"
#include "program.h"
#endif

namespace host::app {
namespace {

bool g_registered = false;
// DIAGNOSIS ONLY, off by default (vkx-host --pass-over-programs FILE, with --continue-past all): programs refused as
// if the translator refused them, so a measurement run can see what the game does after them (the game's own
// compiles of the ~0.9-million-word CS_RaytracingResolve modules stall it at ~1,600 programs). Never how the game runs.
std::set<uint64_t> g_pass_over;
TranslatorConfig g_cfg; // register_translation_provider's; what provide() translates with

gfx::ShaderOverrides g_overrides = gfx::load_builtin_shader_overrides();
// perf-frametime gate 67 (5B): the native pack pixel shaders (GFX_NATIVE_PS_DIR), for translations with native_ps
const gfx::ShaderOverrides& native_ps_overrides() {
    static const gfx::ShaderOverrides set = [] {
        const char* d = std::getenv("GFX_NATIVE_PS_DIR");
        return d && *d ? gfx::load_shader_overrides(d, true) : gfx::ShaderOverrides{};
    }();
    return set;
}
// The override for `hash` under these facts: a native_ps translation looks in the native pixel set first.
const gfx::ShaderOverride* override_for(uint64_t hash, const gfx::TranslationFacts& f) {
    if (f.native_ps) {
        const auto& n = native_ps_overrides();
        if (const auto it = n.stages.find(hash); it != n.stages.end())
            return &it->second;
    }
    const auto it = g_overrides.stages.find(hash);
    return it == g_overrides.stages.end() ? nullptr : &it->second;
}
uint64_t provider_version(uint64_t external_ov);
uint64_t g_base_provider_version = provider_version(0);
uint64_t g_provider_version = g_base_provider_version;

#ifdef HOST_WITH_TRANSLATOR
bool g_log_asked = false; // a game run's (log_programs_asked); not the prebuild's, which prints its own rows

gfx::ProgramStage stage_of(xlat::Stage s) {
    switch (s) {
    case xlat::Stage::vertex:
    case xlat::Stage::export_vertex:
        return gfx::ProgramStage::Vertex;
    case xlat::Stage::pixel:
        return gfx::ProgramStage::Pixel;
    case xlat::Stage::mesh:
        return gfx::ProgramStage::Mesh;
    case xlat::Stage::geometry:
        return gfx::ProgramStage::Geometry;
    case xlat::Stage::compute:
        break;
    }
    return gfx::ProgramStage::Compute;
}

void copy_elements(const std::vector<xlat::Element>& from, std::vector<gfx::StageElement>& to) {
    for (const auto& e : from)
        to.push_back({e.semantic, e.semantic_index, e.reg, e.mask, e.component_type, e.location});
}

// What a translation states it needs beyond the base (xlat::Description::extensions and ::features), by the Vulkan
// name the device is asked for (gfx::TranslationContext::device_enables).
constexpr std::pair<uint32_t, const char*> kExtensionNames[] = {
    {xlat::ext_quad_control, "VK_KHR_shader_quad_control"},
    {xlat::ext_maximal_reconvergence, "VK_KHR_shader_maximal_reconvergence"},
    {xlat::ext_barycentric, "VK_KHR_fragment_shader_barycentric"},
    {xlat::ext_mesh_shader, "VK_EXT_mesh_shader"},
    {xlat::ext_interlock, "VK_EXT_fragment_shader_interlock"},
    {xlat::ext_shader_fma, "VK_KHR_shader_fma"},
    {xlat::ext_subgroup_uniform_control_flow, "VK_KHR_shader_subgroup_uniform_control_flow"},
    {xlat::ext_ray_query, "VK_KHR_ray_query"},
    {xlat::ext_ray_tracing_position_fetch, "VK_KHR_ray_tracing_position_fetch"},
    {xlat::ext_compute_shader_derivatives, "VK_KHR_compute_shader_derivatives"},
};
constexpr std::pair<uint32_t, const char*> kFeatureNames[] = {
    {xlat::feat_int64, "shaderInt64"},
    {xlat::feat_int16, "shaderInt16"},
    {xlat::feat_float16, "shaderFloat16"},
    {xlat::feat_float64, "shaderFloat64"},
    {xlat::feat_clip_distance, "shaderClipDistance"},
    {xlat::feat_buffer_device_address, "bufferDeviceAddress"},
    {xlat::feat_runtime_descriptor_array, "runtimeDescriptorArray"},
    {xlat::feat_int8, "shaderInt8"},
    {xlat::feat_storage_buffer_8bit, "storageBuffer8BitAccess"},
    {xlat::feat_storage_buffer_16bit, "storageBuffer16BitAccess"},
    {xlat::feat_robust_buffer_access2, "robustBufferAccess2"},
    {xlat::feat_null_descriptor, "nullDescriptor"},
    {xlat::feat_storage_buffer_nonuniform, "shaderStorageBufferArrayNonUniformIndexing"},
    {xlat::feat_uniform_texel_dynamic, "shaderUniformTexelBufferArrayDynamicIndexing"},
    {xlat::feat_uniform_texel_nonuniform, "shaderUniformTexelBufferArrayNonUniformIndexing"},
    {xlat::feat_storage_texel_dynamic, "shaderStorageTexelBufferArrayDynamicIndexing"},
    {xlat::feat_storage_texel_nonuniform, "shaderStorageTexelBufferArrayNonUniformIndexing"},
};

// Every name the description states that the device was not created with, space-separated.
std::string lacking(const xlat::Description& d, const gfx::TranslationContext& ctx) {
    std::string out;
    auto check = [&](uint32_t bits, const auto& table) {
        for (const auto& [bit, name] : table)
            if ((bits & bit) && !(ctx.device_enables && ctx.device_enables(name)))
                out += (out.empty() ? "" : " ") + std::string(name);
    };
    check(d.extensions, kExtensionNames);
    check(d.features, kFeatureNames);
    return out;
}

// Every reachable operation of the program with no lowering yet, space-separated, in name order.
std::string missing_operations(std::span<const uint8_t> container, uint32_t payload) {
    xlat::Container c;
    std::string why;
    if (!xlat::parse_container(container, c, why) || payload >= c.fssm.size())
        return {};
    const xlat::Fssm& f = c.fssm[payload];
    xlat::Decoded d;
    xlat::Refusal ref;
    if (!xlat::decode_program(reinterpret_cast<const uint32_t*>(f.code.data()), uint32_t(f.code.size() / 4), f.wave, d,
                              ref))
        return {};
    std::set<std::string> ops;
    for (const xlat::Inst& in : d.insts)
        if (xlat::isa::kInsts[in.op].lower == xlat::isa::Lower::none)
            ops.insert(in.name());
    std::string out;
    for (const std::string& op : ops)
        out += (out.empty() ? "" : " ") + op;
    return out;
}

struct XlatInputStorage {
    xlat::Input in;
    std::vector<xlat::RootImageClassFact> image_classes;
    std::vector<xlat::RootBufferMetaFact> buffer_meta;
    std::vector<xlat::RootImageMetaFact> image_meta;
    std::vector<xlat::UserDataConstFact> user_data_consts;
};

// The program's id for the loop guard's and sampler faults' named stops: its hash, folded (a function of its bytes, so
// a module is the same in every process and the driver's pipeline cache stays warm). 0 is "none".
uint32_t program_id_of(uint64_t hash) {
    const uint32_t id = uint32_t(hash ^ hash >> 32);
    return id ? id : 1;
}

void build_xlat_input(uint64_t hash, const void* bytes, uint64_t size, const gfx::TranslationContext& ctx,
                      XlatInputStorage& s) {
    xlat::Input& in = s.in;
    in.container = std::span<const uint8_t>(static_cast<const uint8_t*>(bytes), size_t(size));
    in.device_flushes_denormals = ctx.device_flushes_denormals;
    in.device_fma = ctx.device_fma;
    in.device_float16 = ctx.device_float16;
    in.device_float16_szinp = ctx.device_float16_szinp;
    in.device_contracts_const_mul = ctx.device_contracts_const_mul;
    in.device_f2i_saturates = ctx.device_f2i_saturates;
    in.device_log2_edges_exact = ctx.device_log2_edges_exact;
    in.device_pack_half_rtz = ctx.device_pack_half_rtz;
    in.device_shift_add_carry_wrong = ctx.device_shift_add_carry_wrong;
    in.device_quad_divergent_implicit_lod = ctx.device_quad_divergent_implicit_lod;
    in.device_storage_8_16bit = ctx.device_storage_8_16bit;
    in.mesh_preferred_workgroup = ctx.mesh_preferred_workgroup;
    in.native_ray_query = ctx.native_ray_query;
    in.native_ray_query_canonical_leak_plug = ctx.native_ray_query;
    in.aligned_wide_loads = g_cfg.aligned_wide_loads;
    in.fast_math = ctx.xlat_fast_math != 0 ? ctx.xlat_fast_math : g_cfg.xlat_fast_math;
    in.device_ray_tracing_position_fetch = ctx.device_ray_tracing_position_fetch;
    in.dual_src_blend = ctx.dual_src_blend;
    in.full_precision_rt_mask = ctx.full_precision_rt_mask;
    // Keep the legacy BDA layout for stock translations. Native heap bindings come from the override ABI.
    in.native_buffer_caps.max_push_data_size = ctx.native_buffer_caps.max_push_data_size;
    in.caps.no_flat_break_scopes = ctx.no_flat_break_scopes;
    // Safe Vulkan Paths (RTX 30/40): the ped skinning programs without the GVN kill fences (translation_kill_fences.h).
    in.caps.no_state_kill_fences = ctx.no_flat_break_scopes && kill_fences_exempt(hash);
    in.quad_sample_mask = ctx.quad_sample_mask;
    in.prune_outputs = ctx.prune_outputs;
    in.live_outputs.bits[0] = ctx.live_outputs.bits[0];
    in.live_outputs.bits[1] = ctx.live_outputs.bits[1];
    in.caps.minmax_orders_zero = ctx.minmax_orders_zero;
    in.caps.raw_access_chains = ctx.raw_access_chains;
    in.caps.subgroup_partitioned = ctx.subgroup_partitioned;
    in.caps.vulkan_memory_model = ctx.vulkan_memory_model;
    in.caps.compute_shader_derivatives = ctx.compute_shader_derivatives;
    in.batched_compute_dispatch = ctx.batched_compute_dispatch;
    in.mesh_split = ctx.mesh_split;
    if (!ctx.root_image_classes.empty()) {
        s.image_classes.reserve(ctx.root_image_classes.size());
        for (const gfx::ImageClassFact& f : ctx.root_image_classes)
            s.image_classes.push_back({f.root_table, f.word1_byte_offset, f.class_mask, f.root_dword});
        in.root_image_classes = s.image_classes;
    }
    if (!ctx.root_buffer_meta.empty()) {
        s.buffer_meta.reserve(ctx.root_buffer_meta.size());
        for (const gfx::BufferMetaFact& f : ctx.root_buffer_meta) {
            xlat::RootBufferMetaFact xf{};
            xf.root_table = f.root_table;
            xf.field_mask = f.field_mask;
            xf.byte_offset = f.byte_offset;
            xf.root_dword = f.root_dword;
            xf.stride = f.stride;
            xf.oob_mode = f.oob_mode;
            xf.format = f.format;
            xf.base_align = f.base_align;
            xf.scalar_extent_min = f.scalar_extent_min;
            s.buffer_meta.push_back(xf);
        }
        in.root_buffer_meta = s.buffer_meta;
    }
    if (!ctx.root_image_meta.empty()) {
        s.image_meta.reserve(ctx.root_image_meta.size());
        for (const gfx::ImageMetaFact& f : ctx.root_image_meta) {
            xlat::RootImageMetaFact xf{};
            xf.root_table = f.root_table;
            xf.field_mask = f.field_mask;
            xf.byte_offset = f.byte_offset;
            xf.root_dword = f.root_dword;
            xf.is_cube_array = f.is_cube_array;
            xf.desc_type = f.desc_type;
            s.image_meta.push_back(xf);
        }
        in.root_image_meta = s.image_meta;
    }
    static_assert(gfx::kConstSpecRuleVersion == xlat::kConstSpecRuleVersion);
    if (!ctx.user_data_consts.empty()) {
        s.user_data_consts.reserve(ctx.user_data_consts.size());
        for (const gfx::UserDataConstFact& f : ctx.user_data_consts)
            s.user_data_consts.push_back({f.root_dword, f.known_mask, f.known_value});
        in.user_data_consts = s.user_data_consts;
    }
    // The loop guard on every pipeline: a loop that never ends (a step the layer read from memory it had not filled)
    // becomes a named stop (range_table.h, kFaultLoopTrip).
    in.loop_guard_faults = g_cfg.loop_guard;
    in.unwritten_sampler_faults = g_cfg.sampler_faults;
    in.program_id = program_id_of(hash);
    // Two-payload vertex containers carry ES in payload 0 and plain VS in payload 1 (translator.md). When slot 86
    // requests payload 1 (no GS), single-payload containers fall back cleanly to payload 0.
    in.payload = ctx.payload;
}

bool refuse_from_xlat_output(uint64_t hash, const xlat::Input& in, const xlat::Output& o,
                             gfx::ProgramTranslation& out) {
    translation_detail::record_translation_refusal(hash, xlat::reason_name(o.refusal.reason), o.refusal.offset);
    char at[32];
    std::snprintf(at, sizeof at, " at +0x%x", o.refusal.offset);
    std::string why = std::string("the translator refused it: ") + xlat::reason_name(o.refusal.reason) + at +
                      (o.refusal.text.empty() ? "" : " " + o.refusal.text) +
                      (o.refusal.detail.empty() ? "" : " (" + o.refusal.detail + ")");
    // Every operation the program lacks, whatever stopped it first: one refusal names the whole gap.
    if (const std::string ops = missing_operations(in.container, in.payload); !ops.empty())
        why += "; missing: " + ops;
    return translation_detail::refuse_program(hash, out, std::move(why));
}

// True the first time `seen` meets `key` (the overrides' run-log lines: one per program and path, not per variant).
template <typename Key> bool first_time(std::mutex& mu, std::set<Key>& seen, std::type_identity_t<Key> key) {
    std::lock_guard lk(mu);
    return seen.emplace(std::move(key)).second;
}

// An override's bytes for this variant. The cache key already names the override's digest, so its bytes or nothing: a
// pack whose entry no longer decompresses to that digest refuses the program rather than caching stock under the key.
bool load_override_payload(uint64_t hash, const gfx::ShaderOverride& entry, bool batched,
                           gfx::ShaderOverridePayload& payload, gfx::ProgramTranslation& out) {
    std::string load_err;
    if (entry.load(batched, payload, load_err))
        return true;
    static std::mutex mu;
    static std::set<std::pair<uint64_t, std::string>> logged;
    const std::string& path = batched ? entry.batched_path : entry.path;
    if (first_time(mu, logged, std::pair{hash, path}))
        runlog_line(true, "[shader-override] unreadable override hash=0x%016llx path=%s (%s); refusing",
                    static_cast<unsigned long long>(hash), path.c_str(), load_err.c_str());
    translation_detail::refuse_program(hash, out, "shader override unreadable: " + load_err);
    return false;
}

void log_override_applied(uint64_t hash, const std::string& path, bool batched, size_t bytes) {
    static std::mutex mu;
    static std::set<std::pair<uint64_t, std::string>> logged;
    if (first_time(mu, logged, std::pair{hash, path}))
        runlog_line(true, "[shader-override]%s hash=0x%016llx bytes=%zu path=%s", batched ? " batched" : "",
                    static_cast<unsigned long long>(hash), bytes, path.c_str());
}

// What an applied override supplies besides its SPIR-V: the direct CBV/SSBO slot and literal-sampler recipes its
// `.desc` names (resolve_override_recipes).
struct AppliedOverride {
    bool applied = false;    // the SPIR-V is a replacement's, not the translation's
    bool has_desc = false;   // its samplers are the `.desc` recipe's
    bool native_abi = false; // its `.desc` says `abi native-v1` (gfx/native_binding_abi.h)
    std::vector<xlat::CbvUboSlot> cbv_ubo;
    std::vector<xlat::BufSsboSlot> buf_ssbo;
    std::vector<xlat::LiteralSampler> samplers;
};

// Everything of `out` but its SPIR-V (already in `out.spirv`) from the description `d` (the translation's, or for a
// replaced program inspect_override_container's) and the override, if one replaced the SPIR-V. A replaced program
// keeps none of the translation's profile-guided slot recipes or declared buffer slots: they describe SPIR-V that is
// not the one that runs.
bool finish_program_translation(uint64_t hash, const gfx::TranslationContext& ctx, uint32_t program_id,
                                const xlat::Description& d, const AppliedOverride& ov, gfx::ProgramTranslation& out,
                                std::vector<xlat::LiteralSampler>& out_samplers, bool from_stock) {
    if (!ov.applied)
        patch_rt_local_shadow_denoise_div9_spirv(hash, out.spirv);
    else if (ctx.dual_src_blend && d.stage == xlat::Stage::pixel)
        (void)xlat::patch_override_dual_src_blend(out.spirv);
    out.program_id = g_cfg.loop_guard || g_cfg.sampler_faults ? program_id : 0;
    out.launch =
        d.launch == xlat::Launch::root_table ? gfx::LaunchLayout::RootTableAddress : gfx::LaunchLayout::RootRegisters;
    out.reads_thread_counts = d.reads_thread_counts;
    out.has_global_store = d.has_global_store;
    out.all_addresses_from_descriptors = d.all_addresses_from_descriptors;
    out.sw_bvh_fallback = d.sw_bvh_fallback_mask();
    out.wave_groups = d.wave_groups;
    for (int i = 0; i < 3; ++i) {
        out.console_group[i] = d.console_group[i];
        out.workgroup[i] = d.workgroup[i];
    }
    out.full_subgroups = d.full_subgroups;
    out.split_record_words = d.split_record_words;
    // A stage the driver would run wider than 32 lanes asks for 32 (gfx/subgroup_32.h); RADV runs pixel and
    // independent compute 64 wide by default, and ACO's mask-to-exec miscompile (Mesa 26.3.2) is wave64 only.
    const uint8_t sg_bit = d.stage == xlat::Stage::compute ? gfx::kSubgroup32Compute
                           : d.stage == xlat::Stage::pixel ? gfx::kSubgroup32Pixel
                           : d.stage == xlat::Stage::mesh  ? gfx::kSubgroup32Mesh
                                                           : uint8_t(0);
    out.required_subgroup_size = gfx::subgroup_32_for(d.required_subgroup_size, sg_bit, ctx.device_subgroup_32_stages);
    out.needs_uniform_control_flow = (d.extensions & xlat::ext_subgroup_uniform_control_flow) != 0;
    out.needs_image_int64_atomics = (d.extensions & xlat::ext_image_int64_atomics) != 0;
    out.shared_bytes = d.shared_bytes;
    out.root_key = d.root_signature_key;
    out.native_abi = ov.applied && ov.native_abi;
    const auto& eff_samplers = (ov.applied && ov.has_desc) ? ov.samplers : d.samplers;
    if (!ov.cbv_ubo.empty() || !ov.buf_ssbo.empty() ||
        (!ov.applied && (!d.cbv_ubo_slots.empty() || !d.buf_ssbo_slots.empty())))
        return translation_detail::refuse_program(hash, out, "shader uses retired descriptor bindings");
    out_samplers = eff_samplers;
    if (d.stage != xlat::Stage::compute)
        for (const auto& s : eff_samplers)
            out.literal_sampler_words.push_back({s.spec_id, {s.words[0], s.words[1], s.words[2], s.words[3]}});
    out.stage = stage_of(d.stage);
    copy_elements(d.inputs, out.inputs);
    copy_elements(d.outputs, out.outputs);
    out.input_words = provided_input_words({{d.input_words.bits[0], d.input_words.bits[1]}}, ov.applied);
    if (from_stock) {
        out.stock_input_words = {{d.input_words.bits[0], d.input_words.bits[1]}};
        out.has_stock_input_words = true;
    } else {
        out.stock_input_words = {};
        out.has_stock_input_words = false;
    }
    out.clip_distances = d.clip_distances;
    out.cull_distances = d.cull_distances;
    out.mesh_max_vertices = d.mesh_max_vertices;
    out.mesh_max_primitives = d.mesh_max_primitives;
    out.declared_buffer_slots.clear();
    out.image_class_slots.clear();
    out.buffer_meta_slots.clear();
    out.image_meta_slots.clear();
    if (!ov.applied) {
        out.declared_buffer_slots = d.declared_buffer_slots;
        out.image_class_slots.reserve(d.image_class_slots.size());
        for (const xlat::ImageClassSlotRecipe& r : d.image_class_slots)
            out.image_class_slots.push_back({stage_of(r.stage), r.root_table, r.root_dword_origin, r.word1_byte_offset,
                                             r.access_flags, r.applied_class_mask, r.unique_origin,
                                             static_cast<uint8_t>(r.rule_version)});
        out.buffer_meta_slots.reserve(d.buffer_meta_slots.size());
        for (const xlat::BufferMetaSlotRecipe& r : d.buffer_meta_slots)
            out.buffer_meta_slots.push_back({stage_of(r.stage), r.root_table, r.used_fields_mask, r.applied_fields_mask,
                                             r.root_dword_origin, r.byte_offset, r.use_count, r.required_base_align,
                                             r.unique_origin, static_cast<uint8_t>(r.rule_version),
                                             r.max_scalar_end_byte});
        out.image_meta_slots.reserve(d.image_meta_slots.size());
        for (const xlat::ImageMetaSlotRecipe& r : d.image_meta_slots)
            out.image_meta_slots.push_back({stage_of(r.stage), r.root_table, r.used_fields_mask, r.applied_fields_mask,
                                            r.root_dword_origin, r.byte_offset, r.use_count, r.applied_is_cube_array,
                                            r.applied_desc_type, r.unique_origin,
                                            static_cast<uint8_t>(r.rule_version)});
    }
    out.buf_ssbo_slots.clear();
    out.cbv_ubo_slots.clear();
    if (ctx.rect_list_stage) {
        xlat::Output r;
        if (!xlat::Translator::rect_list_stage(d.outputs, r))
            return translation_detail::refuse_program(
                hash, out, std::string("the rect-list stage was refused: ") + xlat::reason_name(r.refusal.reason));
        out.rect_stage = std::move(r.spirv);
    }
    return true;
}

// True (and `out` refused) when the description names what the device was not created with.
bool refuse_lacking(uint64_t hash, const xlat::Description& d, const gfx::TranslationContext& ctx,
                    gfx::ProgramTranslation& out) {
    const std::string lacks = lacking(d, ctx);
    if (lacks.empty())
        return false;
    translation_detail::refuse_program(hash, out, "the translation needs " + lacks + ", which this device lacks");
    return true;
}

// Drops `OpDecorate <id> Flat` from every input also decorated PerVertexKHR. A per-vertex input is read raw per
// vertex, so Flat says nothing; Mesa's nir_lower_io lowers the pair to load_per_vertex_input, invalid in a fragment
// shader, and RADV crashes compiling it. Returns how many decorations it dropped.
size_t drop_flat_on_per_vertex(std::vector<uint32_t>& spirv) {
    constexpr uint32_t kOpDecorate = 71, kOpFunction = 54, kFlat = 14, kPerVertexKHR = 5285;
    if (spirv.size() < 5)
        return 0;
    std::set<uint32_t> per_vertex;
    for (size_t i = 5; i < spirv.size();) {
        const uint32_t op = spirv[i] & 0xffffu, n = spirv[i] >> 16;
        if (n == 0 || i + n > spirv.size() || op == kOpFunction)
            break;
        if (op == kOpDecorate && n >= 3 && spirv[i + 2] == kPerVertexKHR)
            per_vertex.insert(spirv[i + 1]);
        i += n;
    }
    if (per_vertex.empty())
        return 0;
    std::vector<uint32_t> kept(spirv.begin(), spirv.begin() + 5);
    kept.reserve(spirv.size());
    size_t dropped = 0;
    size_t i = 5;
    for (; i < spirv.size();) {
        const uint32_t op = spirv[i] & 0xffffu, n = spirv[i] >> 16;
        if (n == 0 || i + n > spirv.size() || op == kOpFunction)
            break;
        if (op == kOpDecorate && n == 3 && spirv[i + 2] == kFlat && per_vertex.count(spirv[i + 1])) {
            ++dropped;
        } else {
            kept.insert(kept.end(), spirv.begin() + i, spirv.begin() + i + n);
        }
        i += n;
    }
    if (!dropped)
        return 0;
    kept.insert(kept.end(), spirv.begin() + i, spirv.end());
    spirv = std::move(kept);
    return dropped;
}

bool prepare_override_spirv(uint64_t hash, const gfx::TranslationContext& ctx, xlat::Stage stage,
                            const std::string& path, std::vector<uint32_t>& spirv, gfx::ProgramTranslation& out) {
    if (ctx.device_drops_flat_on_per_vertex && stage == xlat::Stage::pixel) {
        if (const size_t n = drop_flat_on_per_vertex(spirv)) {
            static std::mutex mu;
            static std::set<uint64_t> logged;
            if (first_time(mu, logged, hash))
                runlog_line(false, "[shader-override] hash=0x%016llx: %zu Flat decorations dropped from per-vertex inputs",
                            static_cast<unsigned long long>(hash), n);
        }
    }
    if (ctx.quad_sample_mask && stage == xlat::Stage::pixel) {
        std::string err;
        if (!xlat::inject_quad_sample_mask_prologue(spirv, err))
            return translation_detail::refuse_program(hash, out, "quad sample mask override " + path + ": " + err);
    }
    return true;
}

bool populate_program_translation(uint64_t hash, const gfx::TranslationContext& ctx, uint32_t program_id,
                                  xlat::Output& o, gfx::ProgramTranslation& out,
                                  std::vector<xlat::LiteralSampler>& out_samplers, bool allow_overrides) {
    const xlat::Description& d = o.desc;
    if (refuse_lacking(hash, d, ctx, out))
        return false;
    out.spirv = std::move(o.spirv);
    AppliedOverride ov;
    if (allow_overrides) {
        if (const gfx::ShaderOverride* ovp = override_for(hash, ctx)) { // gate 67 (5B): native_ps first
            const gfx::ShaderOverride& entry = *ovp;
            const bool batched = ctx.batched_compute_dispatch;
            const std::string& ov_path = batched ? entry.batched_path : entry.path;
            const std::string& ov_err = batched ? entry.batched_error : entry.error;
            const uint64_t digest = batched ? entry.batched_digest : entry.digest;
            gfx::ShaderOverridePayload payload;
            if (digest && !load_override_payload(hash, entry, batched, payload, out))
                return false;
            if (digest) {
                std::string skip_reason;
                xlat::Description exp_desc;
                bool has_exp_desc = false;
                if (!payload.description.empty()) {
                    if (!xlat::parse_override_desc_recipes(payload.description, exp_desc))
                        skip_reason = "could not parse override .desc recipe sidecar";
                    else
                        has_exp_desc = true;
                }
                if (skip_reason.empty() && has_exp_desc && exp_desc.native_abi && d.launch == xlat::Launch::root_table)
                    skip_reason = "a native-v1 override requires register form (root views are heap indices)";
                if (skip_reason.empty()) {
                    (void)xlat::resolve_override_recipes(payload.spirv, has_exp_desc ? &exp_desc : nullptr, o.desc,
                                                         false, false, batched, ov.cbv_ubo, ov.buf_ssbo, ov.samplers,
                                                         skip_reason);
                }
                if (!skip_reason.empty()) {
                    static std::mutex ov_skip_mu;
                    static std::set<std::tuple<uint64_t, std::string, std::string>> ov_skipped;
                    if (first_time(ov_skip_mu, ov_skipped, std::tuple{hash, ov_path, skip_reason}))
                        runlog_line(true,
                                    "[shader-override] %s override hash=0x%016llx path=%s (%s; live cbv=%zu ssbo=%zu "
                                    "samplers=%zu)%s",
                                    batched ? "refusing batched" : "skipping", static_cast<unsigned long long>(hash),
                                    ov_path.c_str(), skip_reason.c_str(), o.desc.cbv_ubo_slots.size(),
                                    o.desc.buf_ssbo_slots.size(), o.desc.samplers.size(),
                                    batched ? "" : "; keeping stock for this variant");
                    if (batched)
                        return translation_detail::refuse_program(hash, out,
                                                                  "batched override rejected: " + skip_reason);
                } else {
                    if (!prepare_override_spirv(hash, ctx, d.stage, ov_path, payload.spirv, out))
                        return false;
                    log_override_applied(hash, ov_path, batched, payload.spirv.size() * 4);
                    out.spirv = std::move(payload.spirv);
                    ov.applied = true;
                    ov.has_desc = has_exp_desc;
                    ov.native_abi = has_exp_desc && exp_desc.native_abi;
                }
            } else if (!ov_err.empty()) {
                static std::mutex ov_err_mu;
                static std::set<std::pair<uint64_t, std::string>> ov_err_logged;
                if (first_time(ov_err_mu, ov_err_logged, std::pair{hash, ov_path}))
                    runlog_line(true,
                                "[shader-override] rejected invalid SPIR-V hash=0x%016llx path=%s (%s); keeping stock",
                                static_cast<unsigned long long>(hash), ov_path.c_str(), ov_err.c_str());
            }
        }
    }
    return finish_program_translation(hash, ctx, program_id, d, ov, out, out_samplers, /*from_stock=*/true);
}

// A lifted override with its `.desc` (every built override has one) replaces the program without a translation: the
// container's parts and the override's own words describe it (xlat::inspect_override_container), so a cold compile
// decodes, lifts, structures and emits nothing. True when this decided the program, `ok` its outcome (the override,
// or refused: unreadable, or needing what the device lacks). False to translate as before: no override for this
// variant, no `.desc`, a container or module the inspection cannot describe (in which case `allow_fallback_override`
// is cleared so the rejected override is never reinstalled on fallback), a batched variant of a program that is not an
// ordinary compute program, or recipes the variant cannot take (a generic variant's direct CBV/SSBO bindings).
bool translate_lifted_override(uint64_t hash, const void* bytes, uint64_t size, const gfx::TranslationContext& ctx,
                               gfx::ProgramTranslation& out, std::vector<xlat::LiteralSampler>& out_samplers, bool& ok,
                               bool& allow_fallback_override) {
    allow_fallback_override = true;
    const gfx::ShaderOverride* ovp = override_for(hash, ctx); // gate 67 (5B): native_ps first
    if (!ovp)
        return false;
    const gfx::ShaderOverride& entry = *ovp;
    const bool batched = ctx.batched_compute_dispatch;
    if (!(batched ? entry.batched_digest : entry.digest))
        return false;
    gfx::ShaderOverridePayload payload;
    if (!load_override_payload(hash, entry, batched, payload, out)) {
        ok = false;
        return true;
    }
    xlat::Description exp_desc;
    if (payload.description.empty() || !xlat::parse_override_desc_recipes(payload.description, exp_desc))
        return false;
    xlat::Description d;
    xlat::Refusal why;
    if (!xlat::inspect_override_container(std::span<const uint8_t>(static_cast<const uint8_t*>(bytes), size_t(size)),
                                          ctx.payload,
                                          /*device_subgroup_size=*/0, payload.spirv, exp_desc, d, why)) {
        static std::mutex mu;
        static std::set<uint64_t> logged;
        if (first_time(mu, logged, hash))
            runlog_line(true, "[shader-override] inspection of override hash=0x%016llx refused (%s: %s); %s",
                        static_cast<unsigned long long>(hash), xlat::reason_name(why.reason), why.detail.c_str(),
                        batched ? "refusing batched variant" : "keeping stock");
        if (batched) {
            ok = translation_detail::refuse_program(hash, out, "batched override inspection refused: " + why.detail);
            return true;
        }
        allow_fallback_override = false;
        return false;
    }
    const bool batched_stage_ok =
        d.stage == xlat::Stage::compute ||
        ((d.stage == xlat::Stage::mesh || d.stage == xlat::Stage::pixel) && exp_desc.native_abi);
    if (batched && (!batched_stage_ok || d.launch != xlat::Launch::registers))
        return false; // the translation refuses it by name
    if (exp_desc.native_abi && d.launch != xlat::Launch::registers)
        return false; // a native-v1 override's root views are heap indices in register form
    AppliedOverride ov;
    std::string skip_reason;
    if (!xlat::resolve_override_recipes(payload.spirv, &exp_desc, d, false, false, batched, ov.cbv_ubo, ov.buf_ssbo,
                                        ov.samplers, skip_reason)) {
        if (batched) {
            static std::mutex mu;
            static std::set<uint64_t> logged;
            if (first_time(mu, logged, hash))
                runlog_line(true, "[shader-override] refusing batched override hash=0x%016llx path=%s (%s)",
                            static_cast<unsigned long long>(hash), entry.batched_path.c_str(), skip_reason.c_str());
            ok = translation_detail::refuse_program(hash, out, "batched override rejected: " + skip_reason);
            return true;
        }
        return false;
    }
    if (refuse_lacking(hash, d, ctx, out)) {
        ok = false;
        return true;
    }
    const std::string& path = batched ? entry.batched_path : entry.path;
    if (!prepare_override_spirv(hash, ctx, d.stage, path, payload.spirv, out)) {
        ok = false;
        return true;
    }
    log_override_applied(hash, path, batched, payload.spirv.size() * 4);
    out.spirv = std::move(payload.spirv);
    ov.applied = true;
    ov.has_desc = true;
    ov.native_abi = exp_desc.native_abi;
    ok = finish_program_translation(hash, ctx, program_id_of(hash), d, ov, out, out_samplers, /*from_stock=*/false);
    return true;
}
#endif

uint64_t provider_version(uint64_t external_ov) {
#ifdef HOST_WITH_TRANSLATOR
    // Keyed on both xlat::kVersion and the translator source digest so main-branch translator fixes invalidate
    // aliases immediately even while kVersion stays constant; unchanged SPIR-V modules still hit their content-keyed
    // binaries in PipelineBinaryStore with zero recompile. Built-in shader overrides are NOT folded here: each
    // overridden stage carries its own per-stage digest in ProvideCacheKey and PipelineAliases so adding/editing a
    // built-in override invalidates only the changed stage(s). The effective native-RT mode is folded in once by
    // host::gfx::start() from the negotiated device state (effective_translator_version).
    const TranslatorConfig& c = g_cfg;
    // Keep constant bits (1<<2 canonical leak plug, 1<<8 immutable zero-span, 1<<25 RT local shadow denoise /9 fix).
    const uint64_t bits = uint64_t(c.loop_guard) | uint64_t(c.sampler_faults) << 1 | (1ull << 2) | (1ull << 8) |
                          uint64_t(c.aligned_wide_loads) << 24 | (1ull << 25);
    uint64_t z = HOST_TRANSLATOR_DIGEST ^ uint64_t(xlat::kVersion) ^ (bits * 0x9e3779b97f4a7c15ull) ^
                 (external_ov ? (external_ov ^ 0x6f76657272696465ull) : 0ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z ^= z >> 31;
    return z ? z : 1ull;
#else
    (void)external_ov;
    return 0;
#endif
}

} // namespace

namespace translation_detail {

#ifdef HOST_WITH_TRANSLATOR
ProvideCacheKey make_provide_cache_key(uint64_t hash, uint64_t size, const gfx::TranslationContext& ctx) {
    gfx::TranslationFacts key_facts = ctx;
    if (ctx.xlat_fast_math == 0 && g_cfg.xlat_fast_math != 0)
        key_facts.xlat_fast_math = g_cfg.xlat_fast_math;
    uint64_t digest = 0;
    if (!ctx.ignore_overrides) {
        if (const gfx::ShaderOverride* ov = override_for(hash, ctx)) { // gate 67 (5B): native_ps first
            if (ctx.batched_compute_dispatch) {
                // Distinguish an overridden stage missing `.batched.spv` from an un-overridden stage (digest=0) so the
                // cache never serves a stale stock batched translation across provider reloads.
                digest = ov->batched_digest ? ov->batched_digest : (ov->digest ^ 0x4e4f424154434831ull);
                if (!digest)
                    digest = 1;
            } else {
                digest = ov->digest;
            }
        }
    }
    return {hash, size, std::move(key_facts), g_base_provider_version, digest};
}

bool log_asked_enabled() noexcept {
    return g_log_asked;
}

bool bind_cached_samplers(uint64_t hash, const std::vector<xlat::LiteralSampler>& samplers,
                          const gfx::TranslationContext& ctx, gfx::ProgramTranslation& out) {
    if (samplers.empty())
        return true;
    if (!ctx.sampler_index)
        return refuse_program(hash, out, "a literal sampler, and the layer gave no sampler index");
    out.specialisation.reserve(out.specialisation.size() + samplers.size());
    for (const xlat::LiteralSampler& s : samplers)
        out.specialisation.emplace_back(s.spec_id, ctx.sampler_index(s.words));
    return true;
}

// One translator per thread (the library's rule: no shared state, no lock); several threads create pipelines at once.
xlat::Translator& thread_translator() {
    thread_local xlat::Translator tr;
    return tr;
}

namespace {
bool same_xlat_output(bool ok_a, const xlat::Output& a, bool ok_b, const xlat::Output& b) {
    return ok_a == ok_b && a.spirv == b.spirv && a.key[0] == b.key[0] && a.key[1] == b.key[1] &&
           a.instructions == b.instructions && a.refusal.reason == b.refusal.reason &&
           a.refusal.offset == b.refusal.offset && a.refusal.text == b.refusal.text &&
           a.refusal.detail == b.refusal.detail && a.desc == b.desc;
}
bool qsm_pair_verify() {
    static const bool on = [] {
        const char* e = std::getenv("VKX_QSM_PAIR_VERIFY");
        return e && *e == '1';
    }();
    return on;
}
} // namespace

bool translate_program_qsm_pair(uint64_t hash, const void* bytes, uint64_t size, const gfx::TranslationContext& ctx,
                                const gfx::TranslationContext& qctx, gfx::ProgramTranslation& out,
                                std::vector<xlat::LiteralSampler>& out_samplers, gfx::ProgramTranslation& qout,
                                std::vector<xlat::LiteralSampler>& q_samplers, bool& qok, bool& paired) {
    paired = false;
    qok = false;
    // translate_program's own paths decide these programs (pass-over, batched, overrides): one at a time.
    if (g_pass_over.count(hash) || ctx.batched_compute_dispatch || override_for(hash, ctx) || override_for(hash, qctx))
        return translate_program(hash, bytes, size, ctx, out, out_samplers);
    // Without an override, translate_program's allow_fallback_override is !ignore_overrides.
    const bool allow_fallback_override = !ctx.ignore_overrides;
    xlat::Translator& tr = thread_translator();
    XlatInputStorage storage, qstorage;
    build_xlat_input(hash, bytes, size, ctx, storage);
    build_xlat_input(hash, bytes, size, qctx, qstorage);
    xlat::Output o, qo;
    bool q_translated = false;
    const bool translated = tr.translate_qsm_pair(storage.in, o, qo, q_translated);
    if (!translated && storage.in.payload != 0 && o.refusal.reason == xlat::Reason::bad_container &&
        o.refusal.detail.rfind("no FSSM payload ", 0) == 0)
        return translate_program(hash, bytes, size, ctx, out, out_samplers); // the payload fallback: one at a time
    paired = true;
    count_qsm_pair(0);
    if (qsm_pair_verify()) {
        xlat::Output vo, vq;
        const bool v_ok = tr.translate(storage.in, vo);
        const bool vq_ok = tr.translate(qstorage.in, vq);
        const bool same = same_xlat_output(translated, o, v_ok, vo) && same_xlat_output(q_translated, qo, vq_ok, vq);
        count_qsm_pair(same ? 2 : 3);
        if (!same)
            runlog_line(true, "[translator] quad-sample-mask pair differs from its own translations: hash=0x%016llx",
                        static_cast<unsigned long long>(hash));
    }
    qok = q_translated ? populate_program_translation(hash, qctx, qstorage.in.program_id, qo, qout, q_samplers,
                                                      allow_fallback_override)
                       : refuse_from_xlat_output(hash, qstorage.in, qo, qout);
    if (!translated)
        return refuse_from_xlat_output(hash, storage.in, o, out);
    return populate_program_translation(hash, ctx, storage.in.program_id, o, out, out_samplers,
                                        allow_fallback_override);
}

bool translate_program(uint64_t hash, const void* bytes, uint64_t size, const gfx::TranslationContext& ctx,
                       gfx::ProgramTranslation& out, std::vector<xlat::LiteralSampler>& out_samplers) {
    if (g_pass_over.count(hash))
        return refuse_program(hash, out,
                              "passed over by --pass-over-programs (DIAGNOSIS ONLY: not refused by the translator)");
    // An overridden compute shader without a valid `.batched.spv` must never silently execute stock `xlat` under
    // batched compute instancing.
    if (ctx.batched_compute_dispatch) {
        if (const auto ov = g_overrides.stages.find(hash);
            ov != g_overrides.stages.end() && !ov->second.batched_digest) {
            if (!ov->second.batched_error.empty()) {
                static std::mutex ov_berr_mu;
                static std::set<std::pair<uint64_t, std::string>> ov_berr_logged;
                bool first_log = false;
                {
                    std::lock_guard lk(ov_berr_mu);
                    first_log = ov_berr_logged.emplace(hash, ov->second.batched_path).second;
                }
                if (first_log)
                    runlog_line(true, "[shader-override] rejected invalid batched SPIR-V hash=0x%016llx path=%s (%s)",
                                static_cast<unsigned long long>(hash), ov->second.batched_path.c_str(),
                                ov->second.batched_error.c_str());
                return refuse_program(hash, out,
                                      "shader override .batched.spv is invalid: " + ov->second.batched_error);
            }
            return refuse_program(hash, out,
                                  "shader override has no .batched.spv variant for batched_compute_dispatch");
        }
    }
    bool allow_fallback_override = !ctx.ignore_overrides;
    if (!ctx.ignore_overrides) {
        if (bool ok = false;
            translate_lifted_override(hash, bytes, size, ctx, out, out_samplers, ok, allow_fallback_override))
            return ok;
    }
    xlat::Translator& tr = thread_translator();
    XlatInputStorage storage;
    build_xlat_input(hash, bytes, size, ctx, storage);
    xlat::Output o;
    if (!tr.translate(storage.in, o)) {
        if (storage.in.payload != 0 && o.refusal.reason == xlat::Reason::bad_container &&
            o.refusal.detail.rfind("no FSSM payload ", 0) == 0) {
            storage.in.payload = 0;
            o = {};
            if (tr.translate(storage.in, o))
                return populate_program_translation(hash, ctx, storage.in.program_id, o, out, out_samplers,
                                                    allow_fallback_override);
        }
        return refuse_from_xlat_output(hash, storage.in, o, out);
    }
    return populate_program_translation(hash, ctx, storage.in.program_id, o, out, out_samplers,
                                        allow_fallback_override);
}

#endif

} // namespace translation_detail

std::string register_translation_provider(const TranslatorConfig& cfg) {
    g_cfg = cfg;
    g_overrides = gfx::load_shader_overrides(cfg.shader_override_dir, false, cfg.custom_compute_only);
    if (cfg.custom_compute_only) {
        size_t count = 0;
        for (const auto& entry : g_overrides.stages)
            count += !entry.second.builtin;
        runlog_line(false, "[shader-override] mixed: %zu custom compute stages, translated graphics", count);
    }
    if (!g_overrides.error.empty())
        runlog_line(true, "[shader-override] refused override pack %s; overrides unscoped", g_overrides.error.c_str());
    g_base_provider_version = provider_version(0);
    g_provider_version = provider_version(g_overrides.external_digest);
#ifdef HOST_WITH_TRANSLATOR
    translation_detail::clear_provide_cache();
    gfx::set_translation_provider(&translation_detail::provide);
    g_registered = true;
    return "[translator] provider registered: host/gfx/translator, version " + std::to_string(xlat::kVersion) + " (" +
           HOST_TRANSLATOR_DIGEST_STR + "), " + translation_provider_identity() +
           (cfg.loop_guard ? ", loop guard on"
                           : ", loop guard off (--loop-guard: a loop that never ends stops by name)");
#else
    return "[translator] none: this build has no translator (VKX_WITH_TRANSLATOR off), so every program has no "
           "translation";
#endif
}

const TranslatorConfig& translation_config() {
    return g_cfg;
}

bool translation_native_rt_effective() {
    const auto* dev = host::gfx::active_device();
    return !dev || dev->supports_native_rt();
}

std::string pass_over_programs(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (!f)
        return "cannot open " + path;
    char line[128];
    while (std::fgets(line, sizeof line, f))
        if (const uint64_t h = std::strtoull(line, nullptr, 16))
            g_pass_over.insert(h);
    std::fclose(f);
    if (!g_pass_over.empty())
        gfx::set_pass_over_query([](uint64_t h) { return g_pass_over.count(h) != 0; });
    else
        gfx::set_pass_over_query({});
    return "";
}
size_t programs_passed_over() {
    return g_pass_over.size();
}

void log_programs_asked() {
#ifdef HOST_WITH_TRANSLATOR
    g_log_asked = true;
#endif
}

std::string translation_provider_identity() {
#ifdef HOST_WITH_TRANSLATOR
    const TranslatorConfig& c = g_cfg;
    const TranslatorConfig d{};
    const bool rt = translation_native_rt_effective();
    std::string ov_tag;
    if (const uint64_t ov = g_overrides.external_digest) {
        char buf[24];
        std::snprintf(buf, sizeof buf, "-ov-%016llx", static_cast<unsigned long long>(ov));
        ov_tag = buf;
    }
    auto tag = [](bool differs, const char* t) { return differs ? std::string(t) : std::string(); };
    return "xlat-" + std::to_string(xlat::kVersion) + "-" + HOST_TRANSLATOR_DIGEST_STR +
           tag(c.loop_guard != d.loop_guard, "-lg") + tag(c.sampler_faults != d.sampler_faults, "-sf") +
           tag(rt, "-rt") + tag(c.aligned_wide_loads, "-awl") +
           (c.xlat_fast_math ? ("-fm" + std::to_string(unsigned(c.xlat_fast_math))) : std::string()) + ov_tag;
#else
    return "none";
#endif
}

uint64_t translation_provider_version() {
    return g_provider_version;
}

uint64_t translation_base_provider_version() {
    return g_base_provider_version;
}

void apply_translation_overrides(gfx::DiagConfig& diag) {
    g_overrides.apply(diag);
}

gfx::InterfaceWords provided_input_words(const gfx::InterfaceWords& translated, bool overridden) {
    return overridden ? gfx::InterfaceWords{{~0ull, ~0ull}} : translated;
}

bool translation_provider_registered() {
    return g_registered;
}

} // namespace host::app
