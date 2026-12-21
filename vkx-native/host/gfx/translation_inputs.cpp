#include "gfx/translation_inputs.h"

#include "gfx/d3d12_xs_internal.h"

#include <xlat/translator.h>

namespace host::gfx {

uint32_t literal_sampler_index(XsDevice* dev, const uint32_t words[4]) {
    HwSamplerDescriptor unindexed{{words[0], words[1], words[2], words[3] & ~0xFFFu}};
    DecodedSamplerState st;
    decode_hw_sampler(unindexed.words, st, 0);
    return install_sampler(dev, unindexed, st, 0);
}

TranslationContext make_translation_context(XsDevice* dev, std::vector<RecordedLiteralSampler>* recorded) {
    TranslationContext tc;
    tc.sampler_index = [dev, recorded](const uint32_t words[4]) {
        const uint32_t idx = literal_sampler_index(dev, words);
        if (recorded)
            recorded->push_back({{words[0], words[1], words[2], words[3]}, idx});
        return idx;
    };
    tc.device_flushes_denormals = dev->ctx->flushes_denormals();
    tc.device_fma = dev->ctx->enables("VK_KHR_shader_fma");
    tc.device_float16 = dev->ctx->enables("shaderFloat16") && dev->ctx->enables("shaderInt16");
    tc.device_float16_szinp = xlat::supports_native_float16_arith(
        dev->ctx->enables("shaderFloat16"), dev->ctx->enables("shaderInt16"), dev->ctx->float16_szinp());
    tc.raw_access_chains = dev->ctx->raw_access_chains_enabled();
    tc.subgroup_partitioned = dev->ctx->subgroup_partitioned_enabled();
    tc.vulkan_memory_model = dev->ctx->vulkan_memory_model_enabled();
    tc.compute_shader_derivatives = dev->ctx->compute_shader_derivatives_enabled();
    tc.xlat_fast_math = dev->ctx->xlat_fast_math_mode();
    tc.device_contracts_const_mul = dev->ctx->contracts_const_mul();
    tc.device_f2i_saturates = dev->ctx->f2i_saturates();
    tc.device_log2_edges_exact = dev->ctx->log2_edges_exact();
    tc.device_pack_half_rtz = dev->ctx->pack_half_rtz();
    tc.device_shift_add_carry_wrong = dev->ctx->shift_add_carry_wrong() != 0;
    tc.minmax_orders_zero = dev->ctx->minmax_orders_zero();
    tc.device_quad_divergent_implicit_lod = dev->ctx->quad_divergent_implicit_lod();
    tc.device_subgroup_32_stages = dev->ctx->subgroup_32_stages();
    tc.device_drops_flat_on_per_vertex = dev->ctx->drops_flat_on_per_vertex();
    tc.device_storage_8_16bit = dev->ctx->enables("shaderInt8") && dev->ctx->enables("shaderInt16") &&
                                dev->ctx->enables("storageBuffer8BitAccess") &&
                                dev->ctx->enables("storageBuffer16BitAccess");
    tc.mesh_preferred_workgroup = dev->ctx->mesh_limits().preferred_invocations;
    tc.native_ray_query = dev->ctx->supports_native_rt();
    tc.device_ray_tracing_position_fetch = dev->ctx->supports_native_rt_position_fetch();
    // Immutable zero-span read sink (unconditionally ON): exposing max_push_data_size removes trailing result selects
    // on non-coherent aligned dword loads while keeping coherent accesses, stores, atomics, and partial/unaligned tails
    // on their existing paths.
    if (dev->ctx->native_buffer_caps().supports_zero_span())
        tc.native_buffer_caps.max_push_data_size = dev->ctx->native_buffer_caps().max_push_data_size;
    // vkd3d-proton paths (diag.proven_paths): plain SPIR-V loads in place of VK_NV_raw_access_chains and no loop break
    // scopes. Buffers stay on device addresses: the translator's descriptor forms for stock programs (cbv_ubo,
    // buf_ssbo and the native-slot witness table at set 2 binding 10) use retired bindings, which pipeline creation
    // refuses (vk_pipelines.cpp spirv_uses_retired_bindings); only native-v1 overrides read heap buffers. Both fields
    // are part of the translation key, so these translations never mix with the default ones.
    if (dev->ctx->config().diag.proven_paths) {
        tc.raw_access_chains = false;
        tc.no_flat_break_scopes = true;
    }
    tc.device_enables = [dev](std::string_view name) { return dev->ctx->enables(name); };
    return tc;
}

const NativeBufferCaps& device_native_buffer_caps(const XsDevice* dev) noexcept {
    static const NativeBufferCaps kEmpty{};
    return (dev && dev->ctx) ? dev->ctx->native_buffer_caps() : kEmpty;
}

bool reinstall_literal_samplers(XsDevice* dev, const std::vector<RecordedLiteralSampler>& samplers) {
    for (const RecordedLiteralSampler& s : samplers)
        if (literal_sampler_index(dev, s.words) != s.index)
            return false;
    return true;
}

} // namespace host::gfx
