#pragma once

// Internal seam between translation.cpp (translator input/output semantics, hashed into HOST_TRANSLATOR_DIGEST) and
// translation_cache.cpp (host LRU cache, in-flight coalescing, refusal logging, test hooks — excluded from
// HOST_TRANSLATOR_DIGEST). Because ProvideCacheKey determines which translations share a cached entry, this header
// stays inside HOST_TRANSLATOR_DIGEST (app/cmake/write_build_stamp.cmake).

#include "translation.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#ifdef HOST_WITH_TRANSLATOR
#include "xlat/translator.h"
#endif

namespace host::app::translation_detail {

// Cache key over every program & device fact that determines a translation's SPIR-V and metadata.
struct ProvideCacheKey {
    uint64_t hash = 0;
    uint64_t size = 0;
    gfx::TranslationFacts facts;
    uint64_t base_version = 0;
    uint64_t override_digest = 0;
    bool operator==(const ProvideCacheKey&) const = default;
};

struct ProvideCacheKeyHash { // the device's facts are fixed for the process: the program and its stage spread the keys
    size_t operator()(const ProvideCacheKey& k) const noexcept {
        const uint64_t nb = (k.facts.native_buffer_caps.supports_zero_span() ? 1ull : 0ull) |
                            (k.facts.native_buffer_caps.supports_native_ssbo() ? 2ull : 0ull) |
                            (k.facts.native_buffer_caps.supports_native_uniform_texel() ? 4ull : 0ull) |
                            (k.facts.native_buffer_caps.supports_native_storage_texel() ? 8ull : 0ull);
        uint64_t h = k.hash ^ (k.size * 0x9E3779B97F4A7C15ull) ^ uint64_t(k.facts.stage) << 56 ^
                     uint64_t(k.facts.payload) << 48 ^ uint64_t(k.facts.rect_list_stage) << 47 ^
                     uint64_t(k.facts.dual_src_blend) << 46 ^ uint64_t(k.facts.full_precision_rt_mask) << 38 ^
                     (nb << 34);
        if (!k.facts.root_image_classes.empty()) {
            h ^= 0x517cc1b727220a95ull ^ uint64_t(gfx::kImageClassSpecRuleVersion) ^
                 (uint64_t(k.facts.root_image_classes.size()) << 8);
            for (const gfx::ImageClassFact& f : k.facts.root_image_classes) {
                const uint64_t packed = uint64_t(f.root_table) | (uint64_t(f.word1_byte_offset) << 8) |
                                        (uint64_t(f.class_mask) << 24) | (uint64_t(f.root_dword) << 32);
                h ^= packed + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
            }
        }
        if (!k.facts.root_buffer_meta.empty()) {
            h ^= 0x50474f424d324132ull ^ uint64_t(gfx::kBufferMetaSpecRuleVersion) ^
                 (uint64_t(k.facts.root_buffer_meta.size()) << 8);
            for (const gfx::BufferMetaFact& f : k.facts.root_buffer_meta) {
                const uint64_t p0 = uint64_t(f.root_table) | (uint64_t(f.field_mask) << 8) |
                                    (uint64_t(f.byte_offset) << 16) | (uint64_t(f.root_dword) << 32) |
                                    (uint64_t(f.stride) << 48);
                const uint64_t p1 = uint64_t(f.oob_mode) | (uint64_t(f.format) << 8) | (uint64_t(f.base_align) << 16);
                h ^= p0 + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
                h ^= p1 + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
                h ^= f.scalar_extent_min + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
            }
        }
        if (!k.facts.root_image_meta.empty()) {
            h ^= 0x50474f494d324132ull ^ uint64_t(gfx::kImageMetaSpecRuleVersion) ^
                 (uint64_t(k.facts.root_image_meta.size()) << 8);
            for (const gfx::ImageMetaFact& f : k.facts.root_image_meta) {
                const uint64_t p0 = uint64_t(f.root_table) | (uint64_t(f.field_mask) << 8) |
                                    (uint64_t(f.byte_offset) << 16) | (uint64_t(f.root_dword) << 32) |
                                    (uint64_t(f.is_cube_array ? 1u : 0u) << 48) | (uint64_t(f.desc_type) << 56);
                h ^= p0 + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
            }
        }
        if (!k.facts.user_data_consts.empty()) {
            h ^= 0x50474f5544433232ull ^ uint64_t(gfx::kConstSpecRuleVersion) ^
                 (uint64_t(k.facts.user_data_consts.size()) << 8);
            for (const gfx::UserDataConstFact& f : k.facts.user_data_consts) {
                const uint64_t p0 = uint64_t(f.root_dword) | (uint64_t(f.known_mask) << 32);
                h ^= p0 + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
                h ^= uint64_t(f.known_value) + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
            }
        }
        if (k.facts.quad_sample_mask)
            h ^= 0x51534d41534b3634ull;
        if (k.facts.auto_cbv_ubo)
            h ^= 0x43425655424f3131ull;
        if (k.facts.auto_buf_ssbo)
            h ^= 0x4255465353424f31ull;
        if (k.facts.minmax_orders_zero)
            h ^= 0x4d4d5a45524f3332ull;
        if (k.facts.raw_access_chains)
            h ^= 0x5241574143434831ull;
        if (k.facts.subgroup_partitioned)
            h ^= 0x5347504152544e31ull;
        if (k.facts.no_flat_break_scopes)
            h ^= 0x4e4f464c41544231ull;
        if (k.facts.batched_compute_dispatch)
            h ^= 0x4241544348435331ull;
        if (k.facts.vulkan_memory_model)
            h ^= 0x564b4d454d4d4431ull;
        if (k.facts.compute_shader_derivatives)
            h ^= 0x4353444552495631ull;
        if (k.facts.xlat_fast_math)
            h ^= 0x584c4154464d0000ull | uint64_t(k.facts.xlat_fast_math);
        if (k.facts.ignore_overrides)
            h ^= 0x49474e4f52454f56ull;
        h ^= k.base_version;
        h ^= k.override_digest * 0x6f76657272696465ull;
        return size_t(h);
    }
};

// Implemented in translation_cache.cpp (excluded from HOST_TRANSLATOR_DIGEST):
void record_translation_refusal(uint64_t hash, const char* reason, uint32_t offset);
bool refuse_program(uint64_t hash, gfx::ProgramTranslation& out, std::string why);
void clear_provide_cache();
#ifdef HOST_WITH_TRANSLATOR
bool provide(uint64_t hash, const void* bytes, uint64_t size, const gfx::TranslationContext& ctx,
             gfx::ProgramTranslation& out);

// Implemented in translation.cpp (hashed into HOST_TRANSLATOR_DIGEST):
ProvideCacheKey make_provide_cache_key(uint64_t hash, uint64_t size, const gfx::TranslationContext& ctx);
bool log_asked_enabled() noexcept;
bool bind_cached_samplers(uint64_t hash, const std::vector<xlat::LiteralSampler>& samplers,
                          const gfx::TranslationContext& ctx, gfx::ProgramTranslation& out);
bool translate_program(uint64_t hash, const void* bytes, uint64_t size, const gfx::TranslationContext& ctx,
                       gfx::ProgramTranslation& out, std::vector<xlat::LiteralSampler>& out_samplers);
// translate_program for `ctx` and for `qctx` (ctx with quad_sample_mask set) from one front end when nothing
// program-specific stands in the way (no override, not passed over, not batched); `paired` false: only `ctx` was
// translated (translate_program), the caller translates `qctx` itself. Returns the plain result, `qok` the sibling's.
bool translate_program_qsm_pair(uint64_t hash, const void* bytes, uint64_t size, const gfx::TranslationContext& ctx,
                                const gfx::TranslationContext& qctx, gfx::ProgramTranslation& out,
                                std::vector<xlat::LiteralSampler>& out_samplers, gfx::ProgramTranslation& qout,
                                std::vector<xlat::LiteralSampler>& q_samplers, bool& qok, bool& paired);
bool qsm_pair_hint() noexcept;
void count_qsm_pair(int which) noexcept; // qsm_pair_stats index
#endif

} // namespace host::app::translation_detail
