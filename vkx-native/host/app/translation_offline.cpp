// Ported from the shared port's host/app/src/translation.cpp (build_xlat_input, refuse_from_xlat_output,
// missing_operations, lacking, the payload fallback in translate_program), without its cache, run log, overrides and
// device context.
#include "app/translation_offline.h"

#include <chrono>

#include <algorithm>
#include <cstdio>
#include <set>
#include <utility>

#include "container.h"
#include "program.h"
#include "xlat/translator.h"

namespace vkx::xlat_offline {
namespace {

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

// What an RTX 50 series device enables under the provider's default device setup (the RTX 5090 on driver 620.85
// and the RX 9070 XT on RADV both list every one of these, VK_KHR_shader_fma included).
constexpr const char* kNvidiaEnables[] = {
    "VK_KHR_shader_fma",
    "VK_KHR_shader_quad_control", "VK_KHR_shader_maximal_reconvergence", "VK_KHR_fragment_shader_barycentric",
    "VK_EXT_mesh_shader", "VK_EXT_fragment_shader_interlock", "VK_KHR_shader_subgroup_uniform_control_flow",
    "VK_KHR_ray_query", "VK_KHR_ray_tracing_position_fetch", "VK_KHR_compute_shader_derivatives",
    "shaderInt64", "shaderInt16", "shaderFloat16", "shaderFloat64", "shaderClipDistance", "bufferDeviceAddress",
    "runtimeDescriptorArray", "shaderInt8", "storageBuffer8BitAccess", "storageBuffer16BitAccess",
    "robustBufferAccess2", "nullDescriptor", "shaderStorageBufferArrayNonUniformIndexing",
    "shaderUniformTexelBufferArrayDynamicIndexing", "shaderUniformTexelBufferArrayNonUniformIndexing",
    "shaderStorageTexelBufferArrayDynamicIndexing", "shaderStorageTexelBufferArrayNonUniformIndexing", nullptr};

bool enables(const DeviceProfile& d, const char* name) {
    if (!d.enables)
        return true; // the portable profile asks for nothing by name
    for (const char* const* e = d.enables; *e; ++e)
        if (std::string_view(*e) == name)
            return true;
    return false;
}

std::string named(const xlat::Description& desc, const DeviceProfile* device) {
    std::string out;
    auto check = [&](uint32_t bits, const auto& table) {
        for (const auto& [bit, name] : table)
            if ((bits & bit) && (!device || !enables(*device, name)))
                out += (out.empty() ? "" : " ") + std::string(name);
    };
    check(desc.extensions, kExtensionNames);
    check(desc.features, kFeatureNames);
    return out;
}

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

uint32_t program_id_of(uint64_t hash) {
    const uint32_t id = uint32_t(hash ^ hash >> 32);
    return id ? id : 1;
}

xlat::Input input_for(std::span<const uint8_t> container, uint64_t hash, uint32_t payload, const DeviceProfile& d) {
    xlat::Input in;
    in.container = container;
    in.device_flushes_denormals = d.flushes_denormals;
    in.mesh_preferred_workgroup = d.mesh_preferred_workgroup;
    in.native_buffer_caps.max_push_data_size = d.max_push_data;
    in.device_contracts_const_mul = d.contracts_const_mul;
    in.device_f2i_saturates = d.f2i_saturates;
    in.device_log2_edges_exact = d.log2_edges_exact;
    in.device_pack_half_rtz = d.pack_half_rtz;
    in.device_shift_add_carry_wrong = d.shift_add_carry_wrong != 0;
    in.caps.minmax_orders_zero = d.minmax_orders_zero;
    in.caps.raw_access_chains = d.raw_access_chains;
    in.device_fma = d.fma;
    in.device_float16 = d.float16;
    in.device_float16_szinp = d.float16_szinp;
    in.device_quad_divergent_implicit_lod = d.quad_divergent_implicit_lod;
    in.device_storage_8_16bit = d.storage_8_16bit;
    in.native_ray_query = d.native_ray_query;
    in.native_ray_query_canonical_leak_plug = d.native_ray_query;
    in.caps.subgroup_partitioned = d.subgroup_partitioned;
    in.caps.vulkan_memory_model = d.vulkan_memory_model;
    in.caps.compute_shader_derivatives = d.compute_shader_derivatives;
    in.program_id = program_id_of(hash);
    in.payload = payload;
    return in;
}

xlat::Translator& translator() {
    thread_local xlat::Translator t;
    return t;
}

} // namespace

const DeviceProfile& portable_profile() {
    static const DeviceProfile p{};
    return p;
}

const DeviceProfile& nvidia_profile() {
    static const DeviceProfile p{.name = "nvidia",
                                 .fma = true,
                                 .float16 = true,
                                 .float16_szinp = true,
                                 .quad_divergent_implicit_lod = true,
                                 .storage_8_16bit = true,
                                 .native_ray_query = true,
                                 .subgroup_partitioned = true,
                                 .vulkan_memory_model = true,
                                 .compute_shader_derivatives = true,
                                 .enables = kNvidiaEnables};
    return p;
}

uint32_t payload_count(std::span<const uint8_t> container) {
    xlat::Container c;
    std::string why;
    return xlat::parse_container(container, c, why) ? uint32_t(c.fssm.size()) : 0;
}

void code_patch_counts(std::span<const uint8_t> container, uint32_t& candidates, uint32_t& applied) {
    xlat::Container c;
    std::string why;
    candidates = applied = 0;
    if (xlat::parse_container(container, c, why)) {
        candidates = c.patch_candidates;
        applied = c.patches_applied;
    }
}

const char* stage_name(int stage) {
    switch (stage) {
    case int(xlat::Stage::vertex): return "vertex";
    case int(xlat::Stage::pixel): return "pixel";
    case int(xlat::Stage::compute): return "compute";
    case int(xlat::Stage::mesh): return "mesh";
    case int(xlat::Stage::export_vertex): return "export_vertex";
    case int(xlat::Stage::geometry): return "geometry";
    }
    return "-";
}

static std::string format_desc(const xlat::Description& D) {
    // Ported from the shared port's translator tool (tools/xlat.cpp format_desc_sidecar, desc_slots off).
    std::string out;
    out.reserve(512);
    auto appendf = [&](const char* fmt, auto... a) {
        char b[512];
        const int n = std::snprintf(b, sizeof b, fmt, a...);
        if (n > 0)
            out.append(b, size_t(std::min<int>(n, int(sizeof b - 1))));
    };
    appendf("key %08x params %u push %u vgprs %u extensions %x features %x\n", D.root_signature_key, D.param_dwords,
            D.push_constant_bytes, D.vgprs, D.extensions, D.features);
    if (D.derivative_leftovers)
        appendf("derivative_leftovers %u exports %u\n", D.derivative_leftovers, D.derivative_leftover_exports);
    if (D.subgroup_early_outs)
        appendf("subgroup_early_outs %u\n", D.subgroup_early_outs);
    if (D.wave_groups > 1)
        appendf("wave_groups %u\n", D.wave_groups);
    if (!D.own_lane_reads.empty()) {
        out += "own_lane_reads";
        for (uint32_t pc : D.own_lane_reads)
            appendf(" 0x%x", pc);
        out += "\n";
    }
    if (!D.own_lane_votes.empty()) {
        out += "own_lane_votes";
        for (uint32_t pc : D.own_lane_votes)
            appendf(" 0x%x", pc);
        out += "\n";
    }
    for (const auto& smp : D.samplers)
        appendf("sampler %u %08x %08x %08x %08x\n", smp.spec_id, smp.words[0], smp.words[1], smp.words[2], smp.words[3]);
    for (const auto& e : D.inputs)
        appendf("input %s %u reg %u loc %u type %u mask %x\n", e.semantic.c_str(), e.semantic_index, e.reg, e.location,
                e.component_type, e.mask);
    for (const auto& e : D.outputs)
        appendf("output %s %u reg %u loc %d type %u mask %x\n", e.semantic.c_str(), e.semantic_index, e.reg,
                int(e.location), e.component_type, e.mask);
    for (const auto& c : D.cbv_ubo_slots)
        appendf("cbv_ubo %u %u %u %u %u %u %d %d\n", c.root_table, c.binding_slot, c.byte_offset, c.root_dword_origin,
                c.use_count, c.declared_bytes, c.has_dynamic_offset, c.applied);
    for (const auto& c : D.buf_ssbo_slots)
        appendf("buf_ssbo %u %u %u %u %u %d %d %d vector_end=%u scalar=%d%s\n", c.root_table, c.binding_slot,
                c.byte_offset, c.root_dword_origin, c.use_count, c.writable, c.requires_stride_align4, c.applied,
                c.bounds.vector_end, c.bounds.scalar_reads, c.bounds.indexed ? " indexed=1" : "");
    return out;
}

Result translate(std::span<const uint8_t> container, uint64_t hash, uint32_t payload, const DeviceProfile& device) {
    Result r;
    xlat::Input in = input_for(container, hash, payload, device);
    xlat::Output o;
    bool ok = translator().translate(in, o);
    if (!ok && in.payload != 0 && o.refusal.reason == xlat::Reason::bad_container) {
        in.payload = 0; // a one-payload container asked for payload 1, as the provider falls back
        o = {};
        ok = translator().translate(in, o);
    }
    r.payload = in.payload;
    r.instructions = o.instructions;
    if (!ok) {
        r.reason = xlat::reason_name(o.refusal.reason);
        r.offset = o.refusal.offset;
        r.detail = o.refusal.text + (o.refusal.detail.empty() ? "" : " (" + o.refusal.detail + ")");
        if (const std::string ops = missing_operations(container, in.payload); !ops.empty())
            r.detail += "; missing: " + ops;
        return r;
    }
    r.stage = int(o.desc.stage);
    r.needs = named(o.desc, nullptr);
    if (const std::string lacks = named(o.desc, &device); !lacks.empty() && device.enables) {
        r.reason = "device-lacks";
        r.detail = lacks;
        return r;
    }
    r.translated = true;
    r.spirv = std::move(o.spirv);
    r.key[0] = o.key[0];
    r.key[1] = o.key[1];
    r.desc = format_desc(o.desc);
    return r;
}

namespace {
std::string output_diff(const xlat::Output& a, const xlat::Output& b) {
    if (a.spirv != b.spirv)
        return "spirv";
    if (a.key[0] != b.key[0] || a.key[1] != b.key[1])
        return "key";
    if (a.instructions != b.instructions)
        return "instructions";
    if (a.refusal.reason != b.refusal.reason || a.refusal.offset != b.refusal.offset ||
        a.refusal.text != b.refusal.text || a.refusal.detail != b.refusal.detail)
        return "refusal";
    if (!(a.desc == b.desc))
        return "desc";
    return {};
}
} // namespace

QsmPairCheck qsm_pair_check(std::span<const uint8_t> container, uint64_t hash, uint32_t payload,
                            const DeviceProfile& device, int mode, bool dual, unsigned order) {
    QsmPairCheck r;
    xlat::Input base = input_for(container, hash, payload, device);
    {
        xlat::Output probe;
        bool ok = translator().translate(base, probe);
        if (!ok && base.payload != 0 && probe.refusal.reason == xlat::Reason::bad_container) {
            base.payload = 0;
            probe = {};
            ok = translator().translate(base, probe);
        }
        (void)ok; // a refusal made once the stage is known (desc.stage set) is compared too
        if (probe.desc.stage != xlat::Stage::pixel)
            return r;
    }
    r.pixel = true;
    using clock = std::chrono::steady_clock;
    for (int v = 0; v < (dual ? 2 : 1); ++v) {
        xlat::Input in = base;
        in.dual_src_blend = v == 1;
        xlat::Input q = in;
        q.quad_sample_mask = true;
        xlat::Output s_plain, s_qsm, p_plain, p_qsm;
        bool s_ok = false, s_qok = false, p_ok = false, p_qok = false;
        auto separate = [&] {
            const auto a = clock::now();
            s_ok = translator().translate(in, s_plain);
            s_qok = translator().translate(q, s_qsm);
            r.separate_us += std::chrono::duration<double, std::micro>(clock::now() - a).count();
        };
        auto pair = [&] {
            const auto a = clock::now();
            bool qok = false;
            p_ok = translator().translate_qsm_pair(in, p_plain, p_qsm, qok);
            p_qok = qok;
            r.pair_us += std::chrono::duration<double, std::micro>(clock::now() - a).count();
        };
        if (mode == 1) {
            separate();
            continue;
        }
        if (mode == 2) {
            pair();
            continue;
        }
        if ((order + unsigned(v)) & 1) {
            pair();
            separate();
        } else {
            separate();
            pair();
        }
        ++r.compared;
        std::string d = s_ok != p_ok ? "result" : output_diff(s_plain, p_plain);
        if (d.empty())
            d = s_qok != p_qok ? "qsm result" : output_diff(s_qsm, p_qsm);
        else
            d = "plain " + d;
        if (d.empty())
            ++r.identical;
        else if (r.first_diff.empty())
            r.first_diff = (v ? "dual " : "") + d;
    }
    return r;
}

} // namespace vkx::xlat_offline
