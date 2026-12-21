#include "gfx/d3d12_pipelines_internal.h"
#include "gfx/rtx_compat.h"
#include "gfx/code_patches/code_patch_table.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <optional>
#include <span>

namespace host::gfx::pipeline_detail {

namespace {

constexpr uint64_t kStoreKindCompute = 0x434f4d5055544531ull;
constexpr uint64_t kStoreKindGplPr = 0x47504c5052455231ull;
constexpr uint64_t kStoreKindGplFs = 0x47504c4652414731ull;
constexpr uint64_t kStoreKindMonoGfx = 0x4d4f4e4f47465831ull;
constexpr uint64_t kDriverKeyCompute = 0x445256434f4d5031ull;
constexpr uint64_t kDriverKeyGplPr = 0x44525647504c5031ull;

// GFX_VRS=1 graphics libraries declare VK_DYNAMIC_STATE_FRAGMENT_SHADING_RATE_KHR (vk_pipelines.cpp), so they are other
// binaries than the same library without it. Their alias and content keys carry the mode, mixed in only when set:
// every key of the default mode is bit-identical to before, compute keys never carry it, and the console keys
// (store_key_pr/fs, the gpl_used.bin manifests) stay the game's, so either mode's run records the same used set.
constexpr uint64_t kVrsLibraryTag = 0x5652534c49423031ull; // "VRSLIB01"

uint64_t stage_override_translator_version(uint64_t base_ver, std::span<const std::optional<uint64_t>> stages,
                                           bool batched = false) noexcept {
    const auto& cfg = runtime_config();
    const DiagConfig& diag = cfg.vk.diag;
    if (!diag.shader_override)
        return base_ver;
    if (!diag.shader_override_scoped)
        return cfg.translator_version; // wildcard override: scope to active translator_version
    uint64_t digest = 0;
    for (size_t i = 0; i < stages.size(); ++i) {
        if (!stages[i] || !diag.shader_is_overridden(*stages[i]))
            continue;
        uint64_t stage =
            batched ? diag.shader_batched_override_digest(*stages[i]) : diag.shader_override_digest(*stages[i]);
        if (!stage) {
            if (batched) {
                // An overridden stage without `.batched.spv` must neither promote across epochs nor alias a stale
                // stock batched binary when translator_version == base_translator_version.
                const uint64_t base_stage = diag.shader_override_digest(*stages[i]);
                return base_stage ? mix2(cfg.translator_version ^ 0x4e4f424154434831ull, base_stage)
                                  : cfg.translator_version;
            }
            return cfg.translator_version; // unreadable or invalid override
        }
        digest = mix2(mix2(digest, i), stage);
    }
    if (!digest)
        return base_ver;
    const uint64_t tag = batched ? 0x5354414745424154ull : 0x53544147454f5631ull;
    return mix2(base_ver ^ tag, digest);
}

uint64_t active_translator_version(std::span<const std::optional<uint64_t>> stages, bool batched = false) noexcept {
    const auto& cfg = runtime_config();
    return stage_override_translator_version(store_active_epoch_version(cfg), stages, batched);
}

uint64_t reusable_translator_version(std::span<const std::optional<uint64_t>> stages, bool batched = false) noexcept {
    const auto& cfg = runtime_config();
    if (!cfg.base_translator_version)
        return active_translator_version(stages, batched);
    return stage_override_translator_version(cfg.base_translator_version, stages, batched);
}

// 128-bit streaming hasher (two independent 64-bit lanes) over everything that determines a compiled pipeline binary
// and its host sidecar metadata (SPIR-V words, specialisation constants, subgroup flags, description state, samplers).
struct ContentHasher {
    uint64_t h1 = 14695981039346656037ull;
    uint64_t h2 = 0x243f6a8885a308d3ull;

    void u64(uint64_t v) noexcept {
        h1 ^= v;
        h1 *= 1099511628211ull;
        uint64_t z = v + 0x9e3779b97f4a7c15ull;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        h2 = ((h2 << 13) | (h2 >> 51)) ^ (z ^ (z >> 31));
        h2 *= 0x517cc1b727220a95ull;
    }
    void u32(uint32_t v) noexcept { u64(v); }
    void bytes(const void* data, size_t n) noexcept {
        u64(n);
        const auto* p = static_cast<const uint8_t*>(data);
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            uint64_t w = 0;
            std::memcpy(&w, p + i, 8);
            u64(w);
        }
        if (i < n) {
            uint64_t tail = 0;
            std::memcpy(&tail, p + i, n - i);
            u64(tail);
        }
    }
    void str(const std::string& s) noexcept { bytes(s.data(), s.size()); }
    void spirv(const std::vector<uint32_t>& words) noexcept { bytes(words.data(), words.size() * 4); }
    void spec(const std::vector<std::pair<uint32_t, uint32_t>>& sp) noexcept {
        u64(sp.size());
        for (auto [id, v] : sp)
            u64(uint64_t(id) | (uint64_t(v) << 32));
    }
    void samplers(const std::vector<RecordedLiteralSampler>& list) noexcept {
        u64(list.size());
        for (const auto& s : list) {
            bytes(s.words, sizeof s.words);
            u32(s.index);
        }
    }
    void image_class_facts(const std::vector<ImageClassFact>& facts) noexcept {
        if (facts.empty())
            return;
        u64(0x50474f434b364301ull ^ uint64_t(kImageClassSpecRuleVersion));
        u64(facts.size());
        for (const ImageClassFact& f : facts) {
            const uint64_t packed = uint64_t(f.root_table) | (uint64_t(f.word1_byte_offset) << 8) |
                                    (uint64_t(f.class_mask) << 24) | (uint64_t(f.root_dword) << 32);
            u64(packed);
        }
    }
    void buffer_meta_facts(const std::vector<BufferMetaFact>& facts) noexcept {
        if (facts.empty())
            return;
        u64(0x50474f434b424d01ull ^ uint64_t(kBufferMetaSpecRuleVersion));
        u64(facts.size());
        for (const BufferMetaFact& f : facts) {
            const uint64_t p0 = uint64_t(f.root_table) | (uint64_t(f.field_mask) << 8) |
                                (uint64_t(f.byte_offset) << 16) | (uint64_t(f.root_dword) << 32) |
                                (uint64_t(f.stride) << 48);
            const uint64_t p1 = uint64_t(f.oob_mode) | (uint64_t(f.format) << 8) | (uint64_t(f.base_align) << 16);
            u64(p0);
            u64(p1);
            u64(f.scalar_extent_min);
        }
    }
    void image_meta_facts(const std::vector<ImageMetaFact>& facts) noexcept {
        if (facts.empty())
            return;
        u64(0x50474f434b494d01ull ^ uint64_t(kImageMetaSpecRuleVersion));
        u64(facts.size());
        for (const ImageMetaFact& f : facts) {
            const uint64_t p0 = uint64_t(f.root_table) | (uint64_t(f.field_mask) << 8) |
                                (uint64_t(f.byte_offset) << 16) | (uint64_t(f.root_dword) << 32) |
                                (uint64_t(f.is_cube_array ? 1u : 0u) << 48) | (uint64_t(f.desc_type) << 56);
            u64(p0);
        }
    }
    void user_data_const_facts(const std::vector<UserDataConstFact>& facts) noexcept {
        if (facts.empty())
            return;
        u64(0x50474f434b554401ull ^ uint64_t(kConstSpecRuleVersion));
        u64(facts.size());
        for (const UserDataConstFact& f : facts) {
            const uint64_t p0 = uint64_t(f.root_dword) | (uint64_t(f.known_mask) << 32);
            u64(p0);
            u32(f.known_value);
        }
    }
    void pgo_facts(const PgoSpecFacts& facts) noexcept {
        image_class_facts(facts.image_classes);
        buffer_meta_facts(facts.buffer_meta);
        image_meta_facts(facts.image_meta);
        user_data_const_facts(facts.user_data_consts);
    }
    StoreKey finish() const noexcept { return {h1, h2}; }
};

} // namespace

uint64_t mix2(uint64_t h, uint64_t v) noexcept {
    h ^= v + 0x517cc1b727220a95ull + (h << 7) + (h >> 3);
    return h;
}

// A program a code patch record names (code_patches/code_patch_table.h) keys apart by its records, like rtx_compat's
// cache_kind: its translation takes them, while every other program's translation is the same with or without the
// table. So editing the table re-keys only the programs it names and a prepared store stays warm for the rest; a
// program whose records went away keys as it did before it had any. Only `hi` moves: `lo` keeps naming the program.
uint64_t mix_code_patches(uint64_t hi, uint64_t program) noexcept {
    const uint64_t id = program ? vkx_code_patches::identity(program) : 0;
    return id ? mix2(hi ^ 0x434f444550415443ull, id) : hi;
}

StoreKey store_key_compute(uint64_t hash, uint64_t size) noexcept {
    // Change only the affected stage identities, including derived batched and
    // specialized keys. Preserve the rest of the user's prepared pipeline store.
    return {hash, mix_code_patches(
                      mix2(rtx_compat::cache_kind(hash, kStoreKindCompute, runtime_config().vk.rtx_compat), size), hash)};
}

StoreKey store_key_compute_batched(uint64_t hash, uint64_t size) noexcept {
    const StoreKey base = store_key_compute(hash, size);
    return {base.lo ^ kStoreKindComputeBatchedLoTag, mix2(base.hi, 0x57474d4150435331ull)};
}

uint64_t mix2_buffer_meta_facts(uint64_t hi, uint64_t domain, const std::vector<BufferMetaFact>& facts) noexcept {
    if (facts.empty())
        return hi;
    hi = mix2(hi, domain ^ uint64_t(kBufferMetaSpecRuleVersion));
    hi = mix2(hi, uint64_t(facts.size()));
    for (const BufferMetaFact& f : facts) {
        const uint64_t p0 = uint64_t(f.root_table) | (uint64_t(f.field_mask) << 8) | (uint64_t(f.byte_offset) << 16) |
                            (uint64_t(f.root_dword) << 32) | (uint64_t(f.stride) << 48);
        const uint64_t p1 = uint64_t(f.oob_mode) | (uint64_t(f.format) << 8) | (uint64_t(f.base_align) << 16);
        hi = mix2(mix2(mix2(hi, p0), p1), f.scalar_extent_min);
    }
    return hi;
}

uint64_t mix2_image_meta_facts(uint64_t hi, uint64_t domain, const std::vector<ImageMetaFact>& facts) noexcept {
    if (facts.empty())
        return hi;
    hi = mix2(hi, domain ^ uint64_t(kImageMetaSpecRuleVersion));
    hi = mix2(hi, uint64_t(facts.size()));
    for (const ImageMetaFact& f : facts) {
        const uint64_t p0 = uint64_t(f.root_table) | (uint64_t(f.field_mask) << 8) | (uint64_t(f.byte_offset) << 16) |
                            (uint64_t(f.root_dword) << 32) | (uint64_t(f.is_cube_array ? 1u : 0u) << 48) |
                            (uint64_t(f.desc_type) << 56);
        hi = mix2(hi, p0);
    }
    return hi;
}

uint64_t mix2_user_data_const_facts(uint64_t hi, uint64_t domain,
                                    const std::vector<UserDataConstFact>& facts) noexcept {
    if (facts.empty())
        return hi;
    hi = mix2(hi, domain ^ uint64_t(kConstSpecRuleVersion));
    hi = mix2(hi, uint64_t(facts.size()));
    for (const UserDataConstFact& f : facts) {
        const uint64_t p0 = uint64_t(f.root_dword) | (uint64_t(f.known_mask) << 32);
        hi = mix2(mix2(hi, p0), uint64_t(f.known_value));
    }
    return hi;
}

StoreKey store_key_compute_with_facts(uint64_t hash, uint64_t size, const PgoSpecFacts& facts) noexcept {
    StoreKey base = store_key_compute(hash, size);
    if (!facts.empty()) {
        base.lo = GplCache::mix_pgo_facts(base.lo, facts);
        uint64_t hi = base.hi;
        if (!facts.image_classes.empty()) {
            hi = mix2(hi, 0x50474f4353364301ull ^ uint64_t(kImageClassSpecRuleVersion));
            hi = mix2(hi, uint64_t(facts.image_classes.size()));
            for (const ImageClassFact& f : facts.image_classes) {
                const uint64_t packed = uint64_t(f.root_table) | (uint64_t(f.word1_byte_offset) << 8) |
                                        (uint64_t(f.class_mask) << 24) | (uint64_t(f.root_dword) << 32);
                hi = mix2(hi, packed);
            }
        }
        hi = mix2_buffer_meta_facts(hi, 0x50474f4353424d01ull, facts.buffer_meta);
        hi = mix2_image_meta_facts(hi, 0x50474f4353494d01ull, facts.image_meta);
        hi = mix2_user_data_const_facts(hi, 0x50474f4353554401ull, facts.user_data_consts);
        base.hi = hi;
    }
    return base;
}

GplCache::PrKey make_pr_key(const GraphicsPipelineDesc& desc) noexcept {
    const bool mesh = desc.ms.present();
    const bool rect = desc.d3d_topology_type == kConsoleRectListType;
    GplCache::PrKey prk{};
    prk.mesh = mesh;
    prk.rect_list = rect;
    prk.vertex_payload = vertex_translation_payload(mesh, desc.gs.present());
    const ShaderProgramRef& main_ref = mesh ? desc.ms : desc.vs;
    prk.main_hash = main_ref.hash_fnv1a;
    prk.main_size = main_ref.size_bytes;
    if (desc.hs.present())
        prk.hs_hash = desc.hs.hash_fnv1a, prk.hs_size = desc.hs.size_bytes;
    if (desc.ds.present())
        prk.ds_hash = desc.ds.hash_fnv1a, prk.ds_size = desc.ds.size_bytes;
    if (desc.gs.present())
        prk.gs_hash = desc.gs.hash_fnv1a, prk.gs_size = desc.gs.size_bytes;
    prk.polygon_mode = desc.vk_raster_state.polygonMode;
    prk.depth_clamp = desc.vk_raster_state.depthClampEnable != VK_FALSE;
    prk.conservative_raster = desc.d3d_rasterizer.conservative_raster;
    return prk;
}

// Whether colour target 0 blends with a second source (D3D12 SRC1 factors: dual-source blending, one target only).
bool blends_dual_source(const GraphicsPipelineDesc& desc) noexcept {
    const VkPipelineColorBlendAttachmentState& a = desc.vk_blend_attachments[0];
    if (!a.blendEnable)
        return false;
    auto src1 = [](VkBlendFactor f) {
        return f == VK_BLEND_FACTOR_SRC1_COLOR || f == VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR ||
               f == VK_BLEND_FACTOR_SRC1_ALPHA || f == VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
    };
    return src1(a.srcColorBlendFactor) || src1(a.dstColorBlendFactor) || src1(a.srcAlphaBlendFactor) ||
           src1(a.dstAlphaBlendFactor);
}

// Bitmask of colour targets 0..7 whose Vulkan RTV format exceeds fp16 precision (32-bit float or 16-bit UNORM/SNORM).
// On the console (v2.d3d12PipelineCache), these targets are rewritten from the FSSM v_cvt_pkrtz_f16_f32 template to
// 32_R / 32_ABGR / UNORM16_ABGR / SNORM16_ABGR; 8-, 10-, 11-11-10- and fp16 targets stay on FP16_ABGR.
bool is_full_precision_vk_format(VkFormat fmt) noexcept {
    switch (fmt) {
    case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_R32G32_SFLOAT:
    case VK_FORMAT_R32G32B32_SFLOAT:
    case VK_FORMAT_R32G32B32A32_SFLOAT:
    case VK_FORMAT_R16_UNORM:
    case VK_FORMAT_R16G16_UNORM:
    case VK_FORMAT_R16G16B16A16_UNORM:
    case VK_FORMAT_R16_SNORM:
    case VK_FORMAT_R16G16_SNORM:
    case VK_FORMAT_R16G16B16A16_SNORM:
        return true;
    default:
        return false;
    }
}

uint8_t full_precision_rt_mask(const GraphicsPipelineDesc& desc) noexcept {
    uint8_t mask = 0;
    const uint32_t n = desc.vk_color_format_count < 8u ? desc.vk_color_format_count : 8u;
    for (uint32_t i = 0; i < n; ++i)
        if (is_full_precision_vk_format(desc.vk_color_formats[i]))
            mask |= uint8_t(1u << i);
    return mask;
}

GplCache::FsKey make_fs_key(const GraphicsPipelineDesc& desc) noexcept {
    GplCache::FsKey fsk{};
    fsk.has_ps = desc.ps.present();
    if (fsk.has_ps)
        fsk.ps_hash = desc.ps.hash_fnv1a, fsk.ps_size = desc.ps.size_bytes;
    fsk.samples = desc.vk_multisample_state.rasterizationSamples;
    fsk.sample_shading = desc.vk_multisample_state.sampleShadingEnable != VK_FALSE;
    std::memcpy(&fsk.min_sample_shading_bits, &desc.vk_multisample_state.minSampleShading, sizeof(uint32_t));
    fsk.dual_src_blend = fsk.has_ps && blends_dual_source(desc);
    fsk.full_precision_rt_mask = fsk.has_ps ? full_precision_rt_mask(desc) : uint8_t(0);
    return fsk;
}

GplCache::FoKey make_fo_key(const VkDeviceContext& ctx, const GraphicsPipelineDesc& desc) noexcept {
    GplCache::FoKey fok{};
    fok.color_count = std::min<uint32_t>(desc.vk_color_format_count, 8u);
    fok.depth_format = ctx.device_format(desc.vk_depth_format);
    fok.stencil_format = ctx.device_format(desc.vk_stencil_format);
    fok.samples = desc.vk_multisample_state.rasterizationSamples;
    const bool dyn_fo = ctx.eds3_fo_dynamic();
    fok.alpha_to_coverage = dyn_fo ? false
                                   : (desc.ps.present() && desc.vk_color_format_count > 0 &&
                                      desc.vk_multisample_state.alphaToCoverageEnable != VK_FALSE);
    fok.sample_mask = ctx.eds3_sample_mask() ? 0xFFFFFFFFu : desc.vk_sample_mask;
    fok.logic_op_enable = dyn_fo ? false : (desc.vk_blend_state.logicOpEnable != VK_FALSE);
    fok.logic_op = ctx.eds2_logic_op() ? VK_LOGIC_OP_NO_OP : desc.vk_blend_state.logicOp;
    for (uint32_t i = 0; i < fok.color_count; ++i) {
        fok.color_formats[i] = ctx.render_format(desc.vk_color_formats[i]);
        if (dyn_fo) {
            fok.attachments[i] = {};
            fok.attachments[i].srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
            fok.attachments[i].dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
            fok.attachments[i].colorBlendOp = VK_BLEND_OP_ADD;
            fok.attachments[i].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            fok.attachments[i].dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
            fok.attachments[i].alphaBlendOp = VK_BLEND_OP_ADD;
            fok.attachments[i].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                                VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        } else {
            fok.attachments[i] = desc.vk_blend_attachments[i];
            if (fok.attachments[i].blendEnable && !ctx.format_supports_blend(fok.color_formats[i]))
                fok.attachments[i].blendEnable = VK_FALSE;
        }
    }
    return fok;
}

StoreKey store_key_pr(const GplCache::PrKey& k) noexcept {
    uint64_t lo = uint64_t(GplCache::PrHash{}(k));
    uint64_t hi = kStoreKindGplPr;
    hi = mix2(hi, k.main_hash ^ (uint64_t(k.mesh) << 63) ^ (uint64_t(k.rect_list) << 62) ^
                      (uint64_t(k.vertex_payload) << 60));
    hi = mix2(hi, k.main_size);
    hi = mix2(hi, k.hs_hash);
    hi = mix2(hi, k.hs_size);
    hi = mix2(hi, k.ds_hash);
    hi = mix2(hi, k.ds_size);
    hi = mix2(hi, k.gs_hash);
    hi = mix2(hi, k.gs_size);
    for (const uint64_t program : {k.main_hash, k.hs_hash, k.ds_hash, k.gs_hash})
        hi = mix_code_patches(hi, program);
    hi = mix2(hi, uint64_t(k.polygon_mode) | (uint64_t(k.depth_clamp) << 8) | (uint64_t(k.conservative_raster) << 16) |
                      (uint64_t(k.patch_control_points) << 32));
    if (!k.root_image_classes.empty()) {
        hi = mix2(hi, 0x50474f5052364301ull ^ uint64_t(kImageClassSpecRuleVersion));
        hi = mix2(hi, uint64_t(k.root_image_classes.size()));
        for (const ImageClassFact& f : k.root_image_classes) {
            const uint64_t packed = uint64_t(f.root_table) | (uint64_t(f.word1_byte_offset) << 8) |
                                    (uint64_t(f.class_mask) << 24) | (uint64_t(f.root_dword) << 32);
            hi = mix2(hi, packed);
        }
    }
    hi = mix2_buffer_meta_facts(hi, 0x50474f5052424d01ull, k.root_buffer_meta);
    hi = mix2_image_meta_facts(hi, 0x50474f5052494d01ull, k.root_image_meta);
    hi = mix2_user_data_const_facts(hi, 0x50474f5052554401ull, k.user_data_consts);
    if (k.prune_outputs) {
        hi = mix2(hi, 0x5052554e45505232ull);
        hi = mix2(hi, k.live_outputs.bits[0]);
        hi = mix2(hi, k.live_outputs.bits[1]);
    }
    if (k.batched) {
        lo = GplCache::mix(lo, 0x42415443484d5331ull);
        hi = mix2(hi, 0x42415443484d5332ull);
    }
    return {lo, hi};
}

StoreKey store_key_fs(const GplCache::FsKey& k) noexcept {
    uint64_t lo = k.ps_hash;
    uint64_t hi = kStoreKindGplFs;
    hi = mix2(hi, k.ps_size);
    if (k.has_ps)
        hi = mix_code_patches(hi, k.ps_hash);
    hi = mix2(hi, uint64_t(k.samples) | (uint64_t(k.sample_shading) << 16) | (uint64_t(k.dual_src_blend) << 17) |
                      (uint64_t(k.full_precision_rt_mask) << 18) | (uint64_t(k.min_sample_shading_bits) << 32));
    if (!k.root_image_classes.empty()) {
        lo = GplCache::mix_image_class_facts(lo, k.root_image_classes);
        hi = mix2(hi, 0x50474f4653364301ull ^ uint64_t(kImageClassSpecRuleVersion));
        hi = mix2(hi, uint64_t(k.root_image_classes.size()));
        for (const ImageClassFact& f : k.root_image_classes) {
            const uint64_t packed = uint64_t(f.root_table) | (uint64_t(f.word1_byte_offset) << 8) |
                                    (uint64_t(f.class_mask) << 24) | (uint64_t(f.root_dword) << 32);
            hi = mix2(hi, packed);
        }
    }
    if (!k.root_buffer_meta.empty()) {
        lo = GplCache::mix_buffer_meta_facts(lo, k.root_buffer_meta);
        hi = mix2_buffer_meta_facts(hi, 0x50474f4653424d01ull, k.root_buffer_meta);
    }
    if (!k.root_image_meta.empty()) {
        lo = GplCache::mix_image_meta_facts(lo, k.root_image_meta);
        hi = mix2_image_meta_facts(hi, 0x50474f4653494d01ull, k.root_image_meta);
    }
    if (!k.user_data_consts.empty()) {
        lo = GplCache::mix_user_data_const_facts(lo, k.user_data_consts);
        hi = mix2_user_data_const_facts(hi, 0x50474f4653554401ull, k.user_data_consts);
    }
    if (k.quad_sample_mask) {
        lo = GplCache::mix(lo, 0x51534d41534b4653ull);
        hi = mix2(hi, 0x51534d41534b3634ull);
    }
    if (k.batched) {
        lo = GplCache::mix(lo, 0x4241544348465331ull);
        hi = mix2(hi, 0x4241544348465332ull);
    }
    return {lo, hi};
}

StoreKey store_key_mono_gfx(const GraphicsPipelineDesc& desc, uint64_t desc_hash, uint32_t root_key,
                            bool depth_clip_enable_ext, uint32_t eds3_fo_mask) noexcept {
    const uint64_t rk_flags =
        uint64_t(root_key) | (uint64_t(depth_clip_enable_ext ? 1u : 0u) << 32) | (uint64_t(eds3_fo_mask & 7u) << 35);
    uint64_t lo = GplCache::mix(desc_hash, rk_flags);
    uint64_t hi = mix2(mix2(kStoreKindMonoGfx, desc_hash), rk_flags);
    const ShaderProgramRef* refs[6] = {&desc.vs, &desc.ms, &desc.hs, &desc.ds, &desc.gs, &desc.ps};
    for (const ShaderProgramRef* r : refs) {
        if (r->present()) {
            lo = GplCache::mix(lo, r->hash_fnv1a);
            hi = mix_code_patches(mix2(mix2(hi, r->hash_fnv1a), r->size_bytes), r->hash_fnv1a);
        }
    }
    return {lo, hi};
}

bool mono_gfx_can_use_alias(const GraphicsPipelineDesc& desc) noexcept {
    const DiagConfig& diag = runtime_config().vk.diag;
    if (!diag.shader_override || !diag.shader_override_scoped)
        return false;
    const ShaderProgramRef* refs[6] = {&desc.vs, &desc.ms, &desc.hs, &desc.ds, &desc.gs, &desc.ps};
    bool any_overridden = false;
    for (const ShaderProgramRef* r : refs) {
        if (!r->present() || !diag.shader_is_overridden(r->hash_fnv1a))
            continue;
        any_overridden = true;
        if (diag.shader_override_digest(r->hash_fnv1a) == 0)
            return false;
    }
    return any_overridden;
}

// Version-scoped alias key: maps (console key, translator_version) -> 128-bit content key so same-version warm starts
// skip CPU shader translation completely, while translator bumps fall through to content-keyed binary restore.
StoreKey alias_key_for(const StoreKey& console_key, uint64_t translator_version) noexcept {
    return {mix2(console_key.lo, translator_version ^ 0xa11a500000000001ull),
            mix2(console_key.hi, translator_version * 0x9e3779b97f4a7c15ull)};
}

StoreKey library_alias_key(const StoreKey& library_key, uint64_t translator_version, bool vrs) noexcept {
    const StoreKey a = alias_key_for(library_key, translator_version);
    return vrs ? StoreKey{mix2(a.lo, kVrsLibraryTag), mix2(a.hi, ~kVrsLibraryTag)} : a;
}

bool PipelineAliases::warm(PipelineBinaryStore& store, StoreKey* out_content, bool* out_promoted) const {
    return store.ensure_alias(active, reusable, out_content, out_promoted);
}

bool PipelineAliases::warm_sidecar(PipelineBinaryStore& store, std::vector<uint8_t>& out_sidecar,
                                   bool* out_promoted) const {
    StoreKey content{};
    return store.ensure_alias(active, reusable, &content, out_promoted) && store.lookup_sidecar(content, out_sidecar);
}

bool PipelineAliases::lookup_sidecar_readonly(const PipelineBinaryStore& store,
                                              std::vector<uint8_t>& out_sidecar) const {
    if (store.lookup_alias_sidecar(active, out_sidecar))
        return true;
    return active != reusable && store.lookup_alias_sidecar(reusable, out_sidecar);
}

bool PipelineAliases::put(PipelineBinaryStore& store, const StoreKey& content) const {
    const bool ok = store.put_alias(active, content);
    if (active != reusable)
        (void)store.put_alias(reusable, content);
    return ok;
}

uint64_t stage_override_digest(uint64_t stage_hash, bool batched) noexcept {
    const DiagConfig& diag = runtime_config().vk.diag;
    if (!diag.shader_override || !diag.shader_override_scoped || !diag.shader_is_overridden(stage_hash))
        return 0;
    return batched ? diag.shader_batched_override_digest(stage_hash) : diag.shader_override_digest(stage_hash);
}

PipelineAliases compute_aliases(const StoreKey& key, uint64_t hash, bool batched) noexcept {
    const std::optional<uint64_t> stage = std::optional{hash};
    const std::span stages{&stage, size_t{1}};
    return {alias_key_for(key, active_translator_version(stages, batched)),
            alias_key_for(key, reusable_translator_version(stages, batched))};
}

LibraryStages pr_library_stages(const GplCache::PrKey& prk) noexcept {
    // Stage order is part of the digest. The pixel-derived live output mask is already in the PR store key.
    const auto stage = [](uint64_t hash, uint64_t size) { return size ? std::optional{hash} : std::nullopt; };
    return {stage(prk.main_hash, prk.main_size), stage(prk.hs_hash, prk.hs_size), stage(prk.ds_hash, prk.ds_size),
            stage(prk.gs_hash, prk.gs_size)};
}

LibraryStages fs_library_stages(const GplCache::FsKey& fsk) noexcept {
    return {fsk.has_ps ? std::optional{fsk.ps_hash} : std::nullopt, std::nullopt, std::nullopt, std::nullopt};
}

PipelineAliases library_aliases(const StoreKey& key, const LibraryStages& stages, bool vrs, bool batched) noexcept {
    return {library_alias_key(key, active_translator_version(stages, batched), vrs),
            library_alias_key(key, reusable_translator_version(stages, batched), vrs)};
}

bool library_has_scoped_override(const LibraryStages& stages) noexcept {
    const DiagConfig& diag = runtime_config().vk.diag;
    if (!diag.shader_override || !diag.shader_override_scoped)
        return false;
    return std::any_of(stages.begin(), stages.end(),
                       [&](const std::optional<uint64_t>& h) { return h && diag.shader_is_overridden(*h); });
}

PipelineAliases pr_aliases(const GplCache::PrKey& prk, bool vrs) noexcept {
    return library_aliases(store_key_pr(prk), pr_library_stages(prk), vrs, prk.batched);
}

PipelineAliases fs_aliases(const GplCache::FsKey& fsk, bool vrs) noexcept {
    return library_aliases(store_key_fs(fsk), fs_library_stages(fsk), vrs, fsk.batched);
}

PipelineAliases mono_gfx_aliases(const GraphicsPipelineDesc& desc, const StoreKey& skey, bool vrs) noexcept {
    const auto stage = [](const ShaderProgramRef& r) {
        return r.present() ? std::optional{r.hash_fnv1a} : std::nullopt;
    };
    const std::array stages{stage(desc.vs), stage(desc.ms), stage(desc.hs),
                            stage(desc.ds), stage(desc.gs), stage(desc.ps)};
    const auto& cfg = runtime_config();
    const DiagConfig& diag = cfg.vk.diag;
    uint64_t ov_digest = 0;
    for (size_t i = 0; i < stages.size(); ++i) {
        if (!stages[i] || !diag.shader_is_overridden(*stages[i]))
            continue;
        const uint64_t d = diag.shader_override_digest(*stages[i]);
        if (d)
            ov_digest = mix2(mix2(ov_digest, i), d);
    }
    const uint64_t active_base = store_active_epoch_version(cfg);
    const uint64_t active_ver = ov_digest ? mix2(active_base ^ 0x4d4f4e4f4f563031ull, ov_digest) : active_base;
    const uint64_t reuse_ver = cfg.base_translator_version ? reusable_translator_version(stages) : active_ver;
    return {library_alias_key(skey, active_ver, vrs), library_alias_key(skey, reuse_ver, vrs)};
}

StoreKey content_key_compute(const ProgramTranslation& t, const std::vector<RecordedLiteralSampler>& samplers,
                             const PgoSpecFacts* spec_facts) noexcept {
    ContentHasher h;
    h.u64(kStoreKindCompute);
    h.spirv(t.spirv);
    h.spec(t.specialisation);
    h.u32(t.full_subgroups ? 1u : 0u);
    h.u32(t.required_subgroup_size);
    for (uint32_t g : t.console_group)
        h.u32(g);
    h.u32(t.root_key);
    h.u32(uint32_t(t.launch));
    h.u32(t.reads_thread_counts ? 1u : 0u);
    if (t.wave_groups > 1) // keyed only when used, so every other key is unchanged
        h.u32(0x57475250u ^ t.wave_groups);
    h.samplers(samplers);
    if (spec_facts && !spec_facts->empty())
        h.pgo_facts(*spec_facts);
    if (t.native_abi)
        h.u64(0x4e41545631435331ull);
    return h.finish();
}

StoreKey driver_binary_key_compute(const ProgramTranslation& t) noexcept {
    ContentHasher h;
    h.u64(kDriverKeyCompute);
    h.spirv(t.spirv);
    h.spec(t.specialisation);
    h.u32(t.full_subgroups ? 1u : 0u);
    h.u32(t.required_subgroup_size);
    h.u32(t.shared_bytes);
    if (t.native_abi)
        h.u64(0x4e41545631435331ull);
    return h.finish();
}

StoreKey content_key_pr(const GplCache::PrKey& prk, const GplPreRasterDesc& prd, uint32_t root_key,
                        const std::vector<StageElement>& vs_inputs, const std::vector<RecordedLiteralSampler>& samplers,
                        bool vrs) noexcept {
    ContentHasher h;
    h.u64(kStoreKindGplPr);
    h.u32(uint32_t(prk.polygon_mode));
    h.u32(prk.depth_clamp ? 1u : 0u);
    h.u32(prk.conservative_raster);
    h.u32(prk.patch_control_points);
    h.u32(prd.stage_count);
    for (uint32_t i = 0; i < prd.stage_count; ++i) {
        const auto& s = prd.stages[i];
        h.u32(uint32_t(s.stage));
        h.u32(s.full_subgroups ? 1u : 0u);
        h.u32(s.required_subgroup_size);
        if (s.native_v1)
            h.u64(0x4e41545631505231ull);
        if (s.spirv)
            h.spirv(*s.spirv);
        else
            h.u64(0);
        if (s.specialisation)
            h.spec(*s.specialisation);
        else
            h.u64(0);
    }
    h.u32(root_key);
    h.u64(vs_inputs.size());
    for (const StageElement& e : vs_inputs) {
        h.str(e.semantic);
        h.u32(e.semantic_index);
        h.u32(e.reg);
        h.u32(e.mask);
        h.u32(e.component_type);
        h.u32(e.location);
    }
    h.samplers(samplers);
    if (!prk.root_image_classes.empty())
        h.image_class_facts(prk.root_image_classes);
    if (!prk.root_buffer_meta.empty())
        h.buffer_meta_facts(prk.root_buffer_meta);
    if (!prk.root_image_meta.empty())
        h.image_meta_facts(prk.root_image_meta);
    if (!prk.user_data_consts.empty())
        h.user_data_const_facts(prk.user_data_consts);
    if (vrs)
        h.u64(kVrsLibraryTag);
    return h.finish();
}

StoreKey driver_binary_key_pr(const GplPreRasterDesc& prd, bool vrs) noexcept {
    ContentHasher h;
    h.u64(kDriverKeyGplPr);
    h.u32(uint32_t(prd.polygon_mode));
    h.u32(prd.depth_clamp_enable ? 1u : 0u);
    h.u32(prd.conservative_raster);
    h.u32(prd.patch_control_points);
    h.u32(prd.stage_count);
    for (uint32_t i = 0; i < prd.stage_count; ++i) {
        const auto& s = prd.stages[i];
        h.u32(uint32_t(s.stage));
        h.u32(s.full_subgroups ? 1u : 0u);
        h.u32(s.required_subgroup_size);
        if (s.native_v1)
            h.u64(0x4e41545631505231ull);
        if (s.spirv)
            h.spirv(*s.spirv);
        else
            h.u64(0);
        if (s.specialisation)
            h.spec(*s.specialisation);
        else
            h.u64(0);
    }
    if (vrs)
        h.u64(kVrsLibraryTag);
    return h.finish();
}

StoreKey content_key_fs(const GplCache::FsKey& fsk, const ProgramTranslation& tps,
                        const std::vector<RecordedLiteralSampler>& samplers, bool vrs) noexcept {
    ContentHasher h;
    h.u64(kStoreKindGplFs);
    h.u32(uint32_t(fsk.samples));
    h.u32(fsk.sample_shading ? 1u : 0u);
    h.u32(fsk.min_sample_shading_bits);
    h.spirv(tps.spirv); // a dual-source program's SPIR-V differs (Index 1), so its content key does by itself
    h.spec(tps.specialisation);
    h.u32(tps.full_subgroups ? 1u : 0u);
    h.u32(tps.required_subgroup_size);
    h.samplers(samplers);
    if (!fsk.root_image_classes.empty())
        h.image_class_facts(fsk.root_image_classes);
    if (!fsk.root_buffer_meta.empty())
        h.buffer_meta_facts(fsk.root_buffer_meta);
    if (!fsk.root_image_meta.empty())
        h.image_meta_facts(fsk.root_image_meta);
    if (!fsk.user_data_consts.empty())
        h.user_data_const_facts(fsk.user_data_consts);
    if (vrs)
        h.u64(kVrsLibraryTag);
    if (fsk.quad_sample_mask)
        h.u64(0x51534d41534b4653ull);
    if (tps.native_abi)
        h.u64(0x4e41545631465331ull);
    // A replacement can have the original SPIR-V but conservatively declare more input words. Keep that
    // sidecar separate from the stock sidecar used to resolve pruned PR keys after removing an override,
    // including bypassed overrides whose stock input words are unknown (not yet resolved on demand).
    if (tps.has_stock_input_words && tps.stock_input_words != tps.input_words) {
        h.u64(0x4f564653574f5244ull);
        h.u64(tps.stock_input_words.bits[0]);
        h.u64(tps.stock_input_words.bits[1]);
    } else if (!tps.has_stock_input_words && tps.input_words == InterfaceWords{{~0ull, ~0ull}}) {
        h.u64(0x4f564653554e4b4eull);
    }
    return h.finish();
}

StoreKey content_key_mono_gfx(const HeapGraphicsPipeline& p, const VkDeviceContext& ctx, uint32_t root_key,
                              const std::vector<StageElement>& vs_inputs,
                              const std::vector<RecordedLiteralSampler>& samplers) noexcept {
    auto f32_bits = [](float f) noexcept {
        uint32_t u = 0;
        std::memcpy(&u, &f, sizeof u);
        return u;
    };
    ContentHasher h;
    h.u64(kStoreKindMonoGfx);
    h.u32(p.mesh ? 1u : 0u);
    h.u32(p.quad_sample_mask ? 1u : 0u);
    h.u32(p.patch_control_points);
    h.u32(p.stage_count);
    for (uint32_t i = 0; i < p.stage_count; ++i) {
        const auto& s = p.stages[i];
        h.u32(uint32_t(s.stage));
        h.u32((s.full_subgroups ? 1u : 0u) | (s.native_v1 ? 8u : 0u));
        h.u32(s.required_subgroup_size);
        if (s.spirv)
            h.spirv(*s.spirv);
        else
            h.u64(0);
        if (s.specialisation)
            h.spec(*s.specialisation);
        else
            h.u64(0);
    }
    if (!p.mesh) {
        h.u32(uint32_t(p.topology));
        h.u64(p.bindings.size());
        for (const auto& b : p.bindings) {
            h.u32(b.binding);
            h.u32(b.stride);
            h.u32(uint32_t(b.inputRate));
        }
        h.u64(p.attributes.size());
        for (const auto& a : p.attributes) {
            h.u32(a.location);
            h.u32(a.binding);
            h.u32(uint32_t(a.format));
            h.u32(a.offset);
        }
    }
    if (p.desc) {
        const GraphicsPipelineDesc& d = *p.desc;
        const bool dce = ctx.depth_clip_enable_enabled();
        const bool depth_clamp = dce ? true : (d.vk_raster_state.depthClampEnable != VK_FALSE);
        const bool d3d_clip = d.d3d_rasterizer.depth_clip_enable != 0;
        const uint32_t cons = d.d3d_rasterizer.conservative_raster == 1u ? 1u : 0u;
        h.u32((depth_clamp ? 1u : 0u) | (dce ? 2u : 0u) | (d3d_clip ? 4u : 0u) | (cons << 3u));
        h.u32(d.vk_raster_state.rasterizerDiscardEnable != VK_FALSE ? 1u : 0u);
        h.u32(uint32_t(d.vk_raster_state.polygonMode));
        h.u32(uint32_t(d.vk_raster_state.cullMode));
        h.u32(uint32_t(d.vk_raster_state.frontFace));
        h.u32(d.vk_raster_state.depthBiasEnable != VK_FALSE ? 1u : 0u);
        h.u32(f32_bits(d.vk_raster_state.depthBiasConstantFactor));
        h.u32(f32_bits(d.vk_raster_state.depthBiasClamp));
        h.u32(f32_bits(d.vk_raster_state.depthBiasSlopeFactor));
        h.u32(f32_bits(d.vk_raster_state.lineWidth));

        const VkSampleMask sample_mask = p.quad_sample_mask ? 0xFFFFFFFFu : d.vk_sample_mask;
        h.u32(uint32_t(d.vk_multisample_state.rasterizationSamples));
        h.u32(d.vk_multisample_state.sampleShadingEnable != VK_FALSE ? 1u : 0u);
        h.u32(f32_bits(d.vk_multisample_state.minSampleShading));
        h.u32(d.vk_multisample_state.alphaToCoverageEnable != VK_FALSE ? 1u : 0u);
        h.u32(d.vk_multisample_state.alphaToOneEnable != VK_FALSE ? 1u : 0u);
        h.u32(sample_mask);

        const auto& ds = d.vk_depth_stencil_state;
        h.u32((ds.depthTestEnable != VK_FALSE ? 1u : 0u) | (ds.depthWriteEnable != VK_FALSE ? 2u : 0u) |
              (ds.depthBoundsTestEnable != VK_FALSE ? 4u : 0u) | (ds.stencilTestEnable != VK_FALSE ? 8u : 0u));
        h.u32(uint32_t(ds.depthCompareOp));
        h.u32(f32_bits(ds.minDepthBounds));
        h.u32(f32_bits(ds.maxDepthBounds));
        for (const VkStencilOpState& st : {ds.front, ds.back}) {
            h.u32(uint32_t(st.failOp));
            h.u32(uint32_t(st.passOp));
            h.u32(uint32_t(st.depthFailOp));
            h.u32(uint32_t(st.compareOp));
            h.u32(st.compareMask);
            h.u32(st.writeMask);
            h.u32(st.reference);
        }

        const uint32_t color_count = std::min<uint32_t>(d.vk_color_format_count, 8u);
        h.u32(color_count);
        h.u32(d.vk_blend_state.logicOpEnable != VK_FALSE ? 1u : 0u);
        h.u32(uint32_t(d.vk_blend_state.logicOp));
        for (uint32_t i = 0; i < color_count; ++i) {
            const VkFormat fmt = ctx.render_format(d.vk_color_formats[i]);
            const auto& ba = d.vk_blend_attachments[i];
            const bool blend_en = ba.blendEnable != VK_FALSE && ctx.format_supports_blend(fmt);
            h.u32(uint32_t(fmt));
            h.u32(blend_en ? 1u : 0u);
            h.u32(uint32_t(ba.srcColorBlendFactor));
            h.u32(uint32_t(ba.dstColorBlendFactor));
            h.u32(uint32_t(ba.colorBlendOp));
            h.u32(uint32_t(ba.srcAlphaBlendFactor));
            h.u32(uint32_t(ba.dstAlphaBlendFactor));
            h.u32(uint32_t(ba.alphaBlendOp));
            h.u32(uint32_t(ba.colorWriteMask));
        }
        h.u32(uint32_t(ctx.device_format(d.vk_rendering_info.depthAttachmentFormat)));
        h.u32(uint32_t(ctx.device_format(d.vk_rendering_info.stencilAttachmentFormat)));
        h.u32(d.vk_rendering_info.viewMask);

        for (VkDynamicState s : d.vk_dynamic_states)
            if ((s != VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE || !p.bindings.empty()) &&
                (s != VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY || !p.mesh))
                h.u32(uint32_t(s));
    }
    if (ctx.vrs())
        h.u64(kVrsLibraryTag);
    if (const uint32_t eds3_mask = ctx.eds3_fo_mask(); eds3_mask != 0u)
        h.u64(0x45445333464f3030ull | uint64_t(eds3_mask));
    h.u32(root_key);
    h.u64(vs_inputs.size());
    for (const StageElement& e : vs_inputs) {
        h.str(e.semantic);
        h.u32(e.semantic_index);
        h.u32(e.reg);
        h.u32(e.mask);
        h.u32(e.component_type);
        h.u32(e.location);
    }
    h.samplers(samplers);
    return h.finish();
}

} // namespace host::gfx::pipeline_detail
