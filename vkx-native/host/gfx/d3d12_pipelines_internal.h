#pragma once

// Internal GPL cache, sidecar/manifest structs, and cross-unit declarations for d3d12_pipelines.

#include "diag/diag.h"
#include "gfx/prepare_stats.h"
#include "gfx/d3d12_xs_internal.h"
#include "gfx/program_ids.h"

#include <fcntl.h>
#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gfx/desc/pipeline_desc.h"
#include "gfx/pipeline_binary_store.h"
#include "gfx/pipeline_capture.h"
#include "gfx/pipeline_scheduler.h"
#include "gfx/topology.h"
#include "gfx/translation_inputs.h"
#include "gfx/translation_provider.h"
#include "os/file.h"
#include "threads/guest_thread.h"

namespace host::gfx {

// Program hashes of a graphics library's stages in the order its alias mixes their override digests (pre-rasterisation:
// VS/MS, HS, DS, GS; fragment: PS first), nullopt where the stage is absent.
using LibraryStages = std::array<std::optional<uint64_t>, 4>;

// Per-device VK_EXT_graphics_pipeline_library pools (areas/design/pipeline-miss.md):
//   - VI (vertex input interface), PR (pre-rasterisation shaders), FS (fragment shader), FO (fragment output interface)
//   - Each pool deduplicates concurrent builds by key via per-slot std::once_flag so N state variants of one shader
//     coalesce onto a single translation and driver compile, then fast-link in < 1 us.
struct GplCache {
    struct ViKey {
        VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        std::vector<VkVertexInputBindingDescription> bindings;
        std::vector<VkVertexInputAttributeDescription> attributes;
        bool operator==(const ViKey& o) const noexcept {
            if (topology != o.topology || bindings.size() != o.bindings.size() ||
                attributes.size() != o.attributes.size())
                return false;
            for (size_t i = 0; i < bindings.size(); ++i)
                if (bindings[i].binding != o.bindings[i].binding || bindings[i].stride != o.bindings[i].stride ||
                    bindings[i].inputRate != o.bindings[i].inputRate)
                    return false;
            for (size_t i = 0; i < attributes.size(); ++i)
                if (attributes[i].location != o.attributes[i].location ||
                    attributes[i].binding != o.attributes[i].binding ||
                    attributes[i].format != o.attributes[i].format || attributes[i].offset != o.attributes[i].offset)
                    return false;
            return true;
        }
    };
    struct PrKey {
        bool mesh = false;
        bool rect_list = false;
        uint8_t vertex_payload = 0; // 0 = export stage (with GS) or non-VS, 1 = plain VS (without GS)
        uint64_t main_hash = 0, main_size = 0;
        uint64_t hs_hash = 0, hs_size = 0;
        uint64_t ds_hash = 0, ds_size = 0;
        uint64_t gs_hash = 0, gs_size = 0;
        VkPolygonMode polygon_mode = VK_POLYGON_MODE_FILL;
        bool depth_clamp = false;
        uint32_t conservative_raster = 0;
        uint32_t patch_control_points = 0;
        // Stage 6C + Stage 2A-2 + Phase 2.2: canonical specialization facts (empty for generic pipelines).
        std::vector<ImageClassFact> root_image_classes;
        std::vector<BufferMetaFact> root_buffer_meta;
        std::vector<ImageMetaFact> root_image_meta;
        std::vector<UserDataConstFact> user_data_consts;
        // Opt-in dead-export pruning (link_live_outputs): the vertex or mesh program writes only `live_outputs`, the
        // words every pixel program linked with this library loads (false = every output, the exact generic key).
        bool prune_outputs = false;
        InterfaceWords live_outputs;
        // Tier 1 Multi-Draw Mesh-Shader Folding: companion `.batched.spv` PR library (false = exact generic key).
        bool batched = false;
        bool operator==(const PrKey&) const = default;
    };
    struct FsKey {
        bool has_ps = false;
        uint64_t ps_hash = 0, ps_size = 0;
        VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
        bool sample_shading = false;
        uint32_t min_sample_shading_bits = 0;
        bool dual_src_blend = false;        // target 0 blends with a second source: the pixel program's mrt1 is Index 1
        uint8_t full_precision_rt_mask = 0; // targets 0..7 with 32-bit float or 16-bit UNORM/SNORM RTV formats
        // Stage 6C + Stage 2A-2 + Phase 2.2: canonical specialization facts (empty for generic pipelines).
        std::vector<ImageClassFact> root_image_classes;
        std::vector<BufferMetaFact> root_buffer_meta;
        std::vector<ImageMetaFact> root_image_meta;
        std::vector<UserDataConstFact> user_data_consts;
        // GDK-GFX-01: opt-in 64-bit 2x2 quad sample mask variant (false = exact existing key, keeps Early-Z).
        bool quad_sample_mask = false;
        // Tier 1 Multi-Draw Mesh-Shader Folding: companion `.batched.spv` FS library (false = exact generic key).
        bool batched = false;
        bool operator==(const FsKey&) const = default;
    };
    struct FoKey {
        uint32_t color_count = 0;
        VkFormat color_formats[8]{};
        VkFormat depth_format = VK_FORMAT_UNDEFINED;
        VkFormat stencil_format = VK_FORMAT_UNDEFINED;
        VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
        bool alpha_to_coverage = false;
        VkSampleMask sample_mask = 0xFFFFFFFFu;
        bool logic_op_enable = false;
        VkLogicOp logic_op = VK_LOGIC_OP_NO_OP;
        VkPipelineColorBlendAttachmentState attachments[8]{};
        bool operator==(const FoKey& o) const noexcept {
            if (color_count != o.color_count || depth_format != o.depth_format || stencil_format != o.stencil_format ||
                samples != o.samples || alpha_to_coverage != o.alpha_to_coverage || sample_mask != o.sample_mask ||
                logic_op_enable != o.logic_op_enable || logic_op != o.logic_op)
                return false;
            for (uint32_t i = 0; i < color_count; ++i) {
                if (color_formats[i] != o.color_formats[i])
                    return false;
                const auto& a = attachments[i];
                const auto& b = o.attachments[i];
                if (a.blendEnable != b.blendEnable || a.srcColorBlendFactor != b.srcColorBlendFactor ||
                    a.dstColorBlendFactor != b.dstColorBlendFactor || a.colorBlendOp != b.colorBlendOp ||
                    a.srcAlphaBlendFactor != b.srcAlphaBlendFactor || a.dstAlphaBlendFactor != b.dstAlphaBlendFactor ||
                    a.alphaBlendOp != b.alphaBlendOp || a.colorWriteMask != b.colorWriteMask)
                    return false;
            }
            return true;
        }
    };

    static uint64_t mix(uint64_t h, uint64_t v) noexcept {
        h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        return h;
    }
    struct ViHash {
        size_t operator()(const ViKey& k) const noexcept {
            uint64_t h = uint64_t(k.topology);
            for (const auto& b : k.bindings)
                h = mix(mix(mix(h, b.binding), b.stride), uint64_t(b.inputRate));
            for (const auto& a : k.attributes)
                h = mix(mix(mix(mix(h, a.location), a.binding), uint64_t(a.format)), a.offset);
            return size_t(h);
        }
    };
    static uint64_t mix_image_class_facts(uint64_t h, const std::vector<ImageClassFact>& facts) noexcept {
        if (facts.empty())
            return h;
        h = mix(h, 0x50474f494d473643ull ^ uint64_t(kImageClassSpecRuleVersion));
        h = mix(h, uint64_t(facts.size()));
        for (const ImageClassFact& f : facts) {
            const uint64_t packed = uint64_t(f.root_table) | (uint64_t(f.word1_byte_offset) << 8) |
                                    (uint64_t(f.class_mask) << 24) | (uint64_t(f.root_dword) << 32);
            h = mix(h, packed);
        }
        return h;
    }
    static uint64_t mix_buffer_meta_facts(uint64_t h, const std::vector<BufferMetaFact>& facts) noexcept {
        if (facts.empty())
            return h;
        h = mix(h, 0x50474f4255463241ull ^ uint64_t(kBufferMetaSpecRuleVersion));
        h = mix(h, uint64_t(facts.size()));
        for (const BufferMetaFact& f : facts) {
            const uint64_t p0 = uint64_t(f.root_table) | (uint64_t(f.field_mask) << 8) |
                                (uint64_t(f.byte_offset) << 16) | (uint64_t(f.root_dword) << 32) |
                                (uint64_t(f.stride) << 48);
            const uint64_t p1 = uint64_t(f.oob_mode) | (uint64_t(f.format) << 8) | (uint64_t(f.base_align) << 16);
            h = mix(mix(mix(h, p0), p1), f.scalar_extent_min);
        }
        return h;
    }
    static uint64_t mix_image_meta_facts(uint64_t h, const std::vector<ImageMetaFact>& facts) noexcept {
        if (facts.empty())
            return h;
        h = mix(h, 0x50474f494d543241ull ^ uint64_t(kImageMetaSpecRuleVersion));
        h = mix(h, uint64_t(facts.size()));
        for (const ImageMetaFact& f : facts) {
            const uint64_t p0 = uint64_t(f.root_table) | (uint64_t(f.field_mask) << 8) |
                                (uint64_t(f.byte_offset) << 16) | (uint64_t(f.root_dword) << 32) |
                                (uint64_t(f.is_cube_array ? 1u : 0u) << 48) | (uint64_t(f.desc_type) << 56);
            h = mix(h, p0);
        }
        return h;
    }
    static uint64_t mix_user_data_const_facts(uint64_t h, const std::vector<UserDataConstFact>& facts) noexcept {
        if (facts.empty())
            return h;
        h = mix(h, 0x50474f5544433232ull ^ uint64_t(kConstSpecRuleVersion));
        h = mix(h, uint64_t(facts.size()));
        for (const UserDataConstFact& f : facts) {
            const uint64_t p0 = uint64_t(f.root_dword) | (uint64_t(f.known_mask) << 32);
            h = mix(mix(h, p0), uint64_t(f.known_value));
        }
        return h;
    }
    static uint64_t mix_pgo_facts(uint64_t h, const PgoSpecFacts& facts) noexcept {
        h = mix_image_class_facts(h, facts.image_classes);
        h = mix_buffer_meta_facts(h, facts.buffer_meta);
        h = mix_image_meta_facts(h, facts.image_meta);
        h = mix_user_data_const_facts(h, facts.user_data_consts);
        return h;
    }
    struct PrHash {
        size_t operator()(const PrKey& k) const noexcept {
            uint64_t h = (uint64_t(k.vertex_payload) << 2) | (uint64_t(k.mesh) << 1) | uint64_t(k.rect_list);
            h = mix(mix(h, k.main_hash), k.main_size);
            h = mix(mix(h, k.hs_hash), k.hs_size);
            h = mix(mix(h, k.ds_hash), k.ds_size);
            h = mix(mix(h, k.gs_hash), k.gs_size);
            h = mix(mix(mix(mix(h, uint64_t(k.polygon_mode)), uint64_t(k.depth_clamp)), k.conservative_raster),
                    k.patch_control_points);
            h = mix_image_class_facts(h, k.root_image_classes);
            h = mix_buffer_meta_facts(h, k.root_buffer_meta);
            h = mix_image_meta_facts(h, k.root_image_meta);
            h = mix_user_data_const_facts(h, k.user_data_consts);
            if (k.prune_outputs)
                h = mix(mix(mix(h, 0x5052554e45505231ull), k.live_outputs.bits[0]), k.live_outputs.bits[1]);
            if (k.batched)
                h = mix(h, 0x42415443484d5331ull);
            return size_t(h);
        }
    };
    struct FsHash {
        size_t operator()(const FsKey& k) const noexcept {
            uint64_t h = uint64_t(k.has_ps);
            h = mix(mix(h, k.ps_hash), k.ps_size);
            h = mix(mix(mix(h, uint64_t(k.samples)), uint64_t(k.sample_shading)), k.min_sample_shading_bits);
            h = mix(h, uint64_t(k.dual_src_blend));
            h = mix(h, uint64_t(k.full_precision_rt_mask));
            h = mix_image_class_facts(h, k.root_image_classes);
            h = mix_buffer_meta_facts(h, k.root_buffer_meta);
            h = mix_image_meta_facts(h, k.root_image_meta);
            h = mix_user_data_const_facts(h, k.user_data_consts);
            if (k.quad_sample_mask)
                h = mix(h, 0x51534d41534b4653ull);
            if (k.batched)
                h = mix(h, 0x4241544348465331ull);
            return size_t(h);
        }
    };
    struct FoHash {
        size_t operator()(const FoKey& k) const noexcept {
            uint64_t h = k.color_count;
            h = mix(mix(h, uint64_t(k.depth_format)), uint64_t(k.stencil_format));
            h = mix(mix(mix(h, uint64_t(k.samples)), uint64_t(k.alpha_to_coverage)), k.sample_mask);
            h = mix(mix(h, uint64_t(k.logic_op_enable)), uint64_t(k.logic_op));
            for (uint32_t i = 0; i < k.color_count; ++i) {
                const auto& a = k.attachments[i];
                h = mix(h, uint64_t(k.color_formats[i]));
                h = mix(mix(mix(mix(h, uint64_t(a.blendEnable)), uint64_t(a.srcColorBlendFactor)),
                            uint64_t(a.dstColorBlendFactor)),
                        uint64_t(a.colorBlendOp));
                h = mix(mix(mix(mix(h, uint64_t(a.srcAlphaBlendFactor)), uint64_t(a.dstAlphaBlendFactor)),
                            uint64_t(a.alphaBlendOp)),
                        uint64_t(a.colorWriteMask));
            }
            return size_t(h);
        }
    };

    struct LibSlot {
        std::once_flag built;
        VkPipeline lib = VK_NULL_HANDLE;
        std::string refusal;
        std::atomic<bool> bound{false};
    };
    struct PrSlot : LibSlot {
        struct DeferredStage {
            const char* name = nullptr;
            ProgramStage stage = ProgramStage::Vertex;
            VkShaderStageFlagBits vk = VK_SHADER_STAGE_VERTEX_BIT;
            uint64_t hash = 0;
            std::vector<uint8_t> bytecode;
        };
        std::once_flag lib_once;
        bool deferred = false;
        bool deferred_cold = false;
        StoreKey store_key{};
        StoreKey alias_key{};
        PrKey prk{};
        std::string identity;
        uint32_t root_key = 0;
        std::vector<StageElement> vs_inputs;
        std::vector<DeclaredBufferSlot> declared_buffer_slots;
        PgoStageRecipe pgo_recipe;
        std::vector<DeferredStage> deferred_stages; // owned copies while deferred; freed in ensure_pr_lib (P3)
        uint64_t code_hash = 0, spec_hash = 0;
        std::atomic<bool> lib_ready{false};
        std::atomic<bool> in_cache{false};
        bool persisted = false;
        std::atomic<PipelineRtUse> rt_use{PipelineRtUse::Unknown};
        std::atomic<bool> all_addresses_from_descriptors{false};
    };
    struct FsSlot : LibSlot {
        std::once_flag lib_once;
        bool deferred = false;
        bool deferred_cold = false;
        StoreKey store_key{};
        StoreKey alias_key{};
        FsKey fsk{};
        float min_sample_shading = 0.0f;
        std::string identity;
        std::vector<DeclaredBufferSlot> declared_buffer_slots;
        PgoStageRecipe pgo_recipe;
        bool pgo_known = false;
        // Creation of another PSO sharing this slot can overlap the worker publishing its validated recipe.
        std::mutex recipe_mu;
        void publish_recipe(PgoStageRecipe recipe, bool known) {
            std::lock_guard lock(recipe_mu);
            pgo_recipe = std::move(recipe);
            pgo_known = known;
        }
        std::shared_ptr<const std::vector<uint8_t>> ps_bytes; // same device-owned snapshot as quad-mask variants
        uint64_t code_hash = 0, spec_hash = 0;
        std::atomic<bool> lib_ready{false};
        std::atomic<bool> in_cache{false};
        bool persisted = false;
        std::atomic<PipelineRtUse> rt_use{PipelineRtUse::Unknown};
        std::atomic<bool> all_addresses_from_descriptors{false};
        // The user interface words the library's pixel program loads, once its translation or stored sidecar states
        // them (dead-export pruning reads them without waiting on the library: published before the flag). Written
        // exactly once: two pipelines sharing this pixel program can both learn the words at the same time, and a
        // reader that saw the flag must never see a second write land under it.
        InterfaceWords input_words;
        std::atomic<bool> input_words_known{false};
        std::once_flag input_words_once;
        void publish_input_words(const InterfaceWords& w) {
            if (input_words_known.load(std::memory_order_acquire))
                return;
            std::call_once(input_words_once, [&] {
                input_words = w;
                input_words_known.store(true, std::memory_order_release);
            });
        }
        InterfaceWords stock_input_words;
        std::atomic<bool> stock_input_words_known{false};
        std::once_flag stock_input_words_once;
        void publish_stock_input_words(const InterfaceWords& w) {
            if (stock_input_words_known.load(std::memory_order_acquire))
                return;
            std::call_once(stock_input_words_once, [&] {
                stock_input_words = w;
                stock_input_words_known.store(true, std::memory_order_release);
            });
        }
        void publish_from_translation(uint64_t ps_hash, const ProgramTranslation& tps) {
            publish_input_words(tps.input_words);
            if (tps.has_stock_input_words)
                publish_stock_input_words(tps.stock_input_words);
            else if (!runtime_config().vk.diag.shader_is_overridden(ps_hash))
                publish_stock_input_words(tps.input_words);
        }
    };

    template <typename Key, typename Slot, typename Hash> struct Pool {
        mutable std::shared_mutex mu;
        std::unordered_map<Key, std::shared_ptr<Slot>, Hash> map;
        std::shared_ptr<Slot> get_or_add(const Key& k) {
            {
                std::shared_lock<std::shared_mutex> lock(mu);
                const auto it = map.find(k);
                if (it != map.end() && it->second)
                    return it->second;
            }
            std::unique_lock<std::shared_mutex> lock(mu);
            auto& s = map[k];
            if (!s)
                s = std::make_shared<Slot>();
            return s;
        }
        std::shared_ptr<Slot> find(const Key& k) const {
            std::shared_lock<std::shared_mutex> lock(mu);
            const auto it = map.find(k);
            return it == map.end() ? nullptr : it->second;
        }
        void destroy_all(VkDevice dev) {
            std::unique_lock<std::shared_mutex> lock(mu);
            for (auto& [k, s] : map)
                if (s && s->lib)
                    vkDestroyPipeline(dev, s->lib, nullptr);
            map.clear();
        }
    };

    struct PrewarmedCompute {
        VkPipeline pipeline = VK_NULL_HANDLE;
        uint32_t console_group[3] = {1, 1, 1};
        uint32_t root_key = 0;
        LaunchLayout launch = LaunchLayout::RootRegisters;
        bool native_abi = false;
        bool reads_thread_counts = false;
        bool has_global_store = true;
        bool all_addresses_from_descriptors = false;
        uint32_t wave_groups = 1;
        uint32_t program_id = 0;
        uint64_t resident_bytes = 0;
        std::vector<DeclaredBufferSlot> declared_buffer_slots;
        PgoStageRecipe pgo_recipe;
        bool pgo_known = false;
        PipelineRtUse rt_use = PipelineRtUse::Unknown;
        PipelineImageUse image_use = PipelineImageUse::Unknown;
        uint8_t sw_bvh_fallback = 0;
    };
    struct PrewarmedPr {
        VkPipeline lib = VK_NULL_HANDLE;
        uint32_t root_key = 0;
        std::vector<StageElement> vs_inputs;
        std::vector<std::pair<uint32_t, uint64_t>> program_ids;
        std::vector<DeclaredBufferSlot> declared_buffer_slots;
        PgoStageRecipe pgo_recipe;
        PipelineRtUse rt_use = PipelineRtUse::Unknown;
        uint8_t sw_bvh_fallback = 0;
        bool all_addresses_from_descriptors = false;
        StoreKey alias_key{}; // the alias it was restored from; a claim expecting another key discards it
    };
    struct PrewarmedFs {
        VkPipeline lib = VK_NULL_HANDLE;
        uint32_t program_id = 0;
        std::vector<DeclaredBufferSlot> declared_buffer_slots;
        PgoStageRecipe pgo_recipe;
        bool pgo_known = false;
        PipelineRtUse rt_use = PipelineRtUse::Unknown;
        uint8_t sw_bvh_fallback = 0;
        bool all_addresses_from_descriptors = false;
        InterfaceWords input_words{};
        bool has_input_words = false;
        StoreKey alias_key{}; // the alias it was restored from; a claim expecting another key discards it
        bool descriptor_free = false;
    };

    Pool<ViKey, LibSlot, ViHash> vi;
    Pool<PrKey, PrSlot, PrHash> pr;
    Pool<FsKey, FsSlot, FsHash> fs;
    Pool<FoKey, LibSlot, FoHash> fo;
    std::atomic<uint32_t> vi_built{0}, pr_built{0}, fs_built{0}, fo_built{0}, fast_links{0};
    std::atomic<uint32_t> pr_bound{0}, fs_bound{0}, compute_bound{0}, gfx_deferred{0};
    std::atomic<uint32_t> frame_restores{0}, worst_frame_restores{0}, lazy_store_misses{0};
    std::atomic<uint64_t> frame_restore_us{0}, worst_frame_restore_us{0}, total_restore_us{0};
    std::atomic<uint32_t> binary_hits{0}, binary_misses{0}, binary_restore_failures{0};
    // Pixel translations made only to learn a fragment library's input words (dead-export pruning, no slot or stored
    // sidecar stated them), and stored sidecars upgraded with the words learnt.
    std::atomic<uint32_t> input_word_translations{0}, input_word_upgrades{0};
    std::atomic<uint32_t> compute_deferred{0}, compute_resident{0}, compute_manifest_prewarmed{0},
        compute_prepare_enqueued{0};
    std::atomic<uint32_t> gpl_manifest_prewarmed{0};
    std::atomic<uint32_t> pruned_pr_bg_upgrades{0};
    std::atomic<uint64_t> compute_resident_bytes{0};
    std::atomic<uint64_t> compute_bg_non_manifest_resident_bytes{0};

    // Background pre-warming of compute pipelines (compute_used.bin) and graphics PR/FS libraries (gpl_used.bin).
    std::mutex prewarm_mu;
    std::condition_variable prewarm_cv;
    std::unordered_map<StoreKey, PrewarmedCompute, StoreKeyHash> prewarmed;
    std::unordered_set<StoreKey, StoreKeyHash> prewarm_in_flight;
    std::unordered_set<StoreKey, StoreKeyHash> prewarm_claimed;
    std::unordered_map<StoreKey, PrewarmedPr, StoreKeyHash> prewarmed_pr;
    std::unordered_set<StoreKey, StoreKeyHash> prewarm_pr_in_flight;
    std::unordered_set<StoreKey, StoreKeyHash> prewarm_pr_claimed;
    std::unordered_map<StoreKey, PrewarmedFs, StoreKeyHash> prewarmed_fs;
    std::unordered_set<StoreKey, StoreKeyHash> prewarm_fs_in_flight;
    std::unordered_set<StoreKey, StoreKeyHash> prewarm_fs_claimed;
    std::atomic<bool> stop_prewarm{false};
    // Single prioritized, content-key-deduplicated scheduler owning all background pipeline work (prewarm restores,
    // slot-62 compute compiles, deferred graphics libraries/links, QSM variants, batched-CS, direct-buffer, and PGO).
    PipelineScheduler scheduler;
    std::atomic<bool> boot_drain_done{false};
    std::atomic<uint32_t> compute_cold_dispatches{0};
    std::atomic<uint32_t> graphics_post_boot_slot55_misses{0};
    std::atomic<uint32_t> graphics_post_boot_slot86_compile_misses{0};
    std::atomic<uint32_t> graphics_post_boot_slot86_restore_misses{0};
    std::atomic<uint32_t> graphics_post_boot_slot86_link_misses{0};
    std::mutex content_mu;
    std::condition_variable content_cv;
    std::unordered_set<StoreKey, StoreKeyHash> building_content;
    std::mutex manifest_mu;
    os::Fd manifest_fd = os::kNoFd;
    std::unordered_set<StoreKey, StoreKeyHash> manifest_keys;
    bool compute_manifest_seeded = false; // true when compute_used.bin loaded >= 1 key at startup
    std::mutex gpl_manifest_mu;
    os::Fd gpl_manifest_fd = os::kNoFd;
    std::unordered_set<StoreKey, StoreKeyHash> gpl_manifest_keys;
    // Immutable after start_compute_prewarm(): keys present in both gpl_used.bin and the binary store.
    std::unordered_set<StoreKey, StoreKeyHash> gpl_preload_keys;
    // Stage hashes of used libraries (gpl_used_stages.bin, guarded by gpl_manifest_mu): an overridden stage's digest
    // moves its libraries' aliases (library_aliases), which a console key alone cannot rebuild.
    os::Fd gpl_stages_fd = os::kNoFd;
    std::unordered_map<StoreKey, LibraryStages, StoreKeyHash> gpl_library_stages;
    // Exact-state graphics PSOs that missed post-boot (gpl_post_boot_psos.bin): paired with pipelines.capture so
    // subsequent runs pre-link them ahead of play during boot prewarm without touching the 50k boot-only PSOs.
    std::mutex post_boot_pso_mu;
    os::Fd post_boot_pso_fd = os::kNoFd;
    std::unordered_set<StoreKey, StoreKeyHash> post_boot_pso_keys;
    // Stage 6C: guarded profile-guided image-class specialization state (allocated lazily only when opt-in enabled).
    struct PgoState;
    std::once_flag pgo_once;
    std::unique_ptr<PgoState> pgo_owner;
    std::atomic<PgoState*> pgo{nullptr}; // lookups may race the first PSO registration
    // GDK-GFX-01: deduplicated PS bytecode cache keyed by (hash, size) so lazy quad_sample_mask variants never
    // duplicate PS bytes per PSO across hundreds of thousands of PSOs.
    struct PsBlobKey {
        uint64_t hash = 0;
        uint64_t size = 0;
        bool operator==(const PsBlobKey&) const = default;
    };
    struct PsBlobKeyHash {
        size_t operator()(const PsBlobKey& k) const noexcept { return size_t(mix(k.hash, k.size)); }
    };
    std::mutex ps_bytes_mu;
    std::unordered_map<PsBlobKey, std::shared_ptr<const std::vector<uint8_t>>, PsBlobKeyHash> ps_bytes;
    // Per-device deduplication for offline direct-buffer prebuild (keyed by store alias key so offline fills destroy
    // temporary VkPipelines without polluting live gpl.pr / gpl.fs slots, and never re-translate shared libraries).
    std::mutex direct_prebuild_mu;
    std::unordered_map<StoreKey, std::shared_ptr<std::once_flag>, StoreKeyHash> direct_prebuild_once;
    std::shared_ptr<std::once_flag> direct_prebuild_flag(const StoreKey& key) {
        std::lock_guard<std::mutex> lock(direct_prebuild_mu);
        auto& f = direct_prebuild_once[key];
        if (!f)
            f = std::make_shared<std::once_flag>();
        return f;
    }
    // Per-device deduplication for offline GPL stage prebuilds (PR, FS, QSM FS) when PipelineBinaryStore is active,
    // kept separate from live `gpl.pr`/`gpl.fs` slots so offline prebuild validates/persists and destroys temporary
    // VkPipelines without consuming `PrSlot::built`/`FsSlot::built` for any subsequent live draw on the same device.
    struct StagePrebuildEntry {
        std::once_flag once;
        bool persisted = false;
        std::string refusal;
        std::vector<StageElement> vs_inputs;
    };
    using QsmPrebuildEntry = StagePrebuildEntry;
    std::mutex qsm_prebuild_mu;
    std::unordered_map<StoreKey, std::shared_ptr<StagePrebuildEntry>, StoreKeyHash> qsm_prebuild;
    std::shared_ptr<StagePrebuildEntry> qsm_prebuild_entry(const StoreKey& key) {
        std::lock_guard<std::mutex> lock(qsm_prebuild_mu);
        auto& e = qsm_prebuild[key];
        if (!e)
            e = std::make_shared<StagePrebuildEntry>();
        return e;
    }
    std::mutex gpl_stage_prebuild_mu;
    std::unordered_map<StoreKey, std::shared_ptr<StagePrebuildEntry>, StoreKeyHash> gpl_stage_prebuild;
    std::shared_ptr<StagePrebuildEntry> gpl_stage_prebuild_entry(const StoreKey& key) {
        std::lock_guard<std::mutex> lock(gpl_stage_prebuild_mu);
        auto& e = gpl_stage_prebuild[key];
        if (!e)
            e = std::make_shared<StagePrebuildEntry>();
        return e;
    }
    // In-process driver-binary deduplication for offline PR and CS prebuilds: maps `driver_binary_key_*`
    // (pure Vulkan pipeline inputs, omitting host-only sidecar metadata like root_key / vs_inputs / console_group)
    // to an already-persisted `content_key_*` so identical Vulkan compiles reuse captured blobs while writing
    // distinct complete sidecars per `content_key_*`.
    std::mutex driver_binary_mu;
    std::unordered_map<StoreKey, StoreKey, StoreKeyHash> driver_binary_ckeys;
    bool find_driver_binary_ckey(const StoreKey& driver_key, StoreKey& out_ckey) {
        std::lock_guard<std::mutex> lock(driver_binary_mu);
        const auto it = driver_binary_ckeys.find(driver_key);
        if (it == driver_binary_ckeys.end())
            return false;
        out_ckey = it->second;
        return true;
    }
    void record_driver_binary_ckey(const StoreKey& driver_key, const StoreKey& ckey) {
        std::lock_guard<std::mutex> lock(driver_binary_mu);
        driver_binary_ckeys.emplace(driver_key, ckey);
    }
    // Shared live VkPipeline handles for multi-PSO batched compute uber-kernel families (keyed by batched_family_id).
    // Owned here and destroyed once in destroy_gpl_cache().
    std::mutex family_batched_mu;
    std::unordered_map<uint64_t, VkPipeline> family_batched_pipelines;
    GplCache();
    ~GplCache();
};

struct SavedGraphicsDesc {
    GraphicsPipelineDesc desc{};
    std::vector<uint8_t> stage_bytes[6]; // VS, HS, DS, GS, PS, MS
    std::shared_ptr<GplCache::LibSlot> fo_slot;
    VkPrimitiveTopology vi_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    uint64_t desc_hash = 0;
    uint32_t root_key = 0;
};

struct DeferredGplLink {
    std::shared_ptr<GplCache::PrSlot> pr_slot;
    std::shared_ptr<GplCache::FsSlot> fs_slot;
    VkPipeline vi_lib = VK_NULL_HANDLE; // built in materialize_graphics when pr_slot->deferred (S3)
    VkPipeline fo_lib = VK_NULL_HANDLE;
    VkPrimitiveTopology vi_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    std::vector<VertexInputElementDesc> input_elements;
    // Set when CreatePipelineState deferred a legacy FS sidecar lacking input_words so boot never translates
    // thousands of unused shipped pixel shaders synchronously; materialize_graphics resolves pruning on first draw.
    bool retry_prune_on_materialize = false;
    // Set when CreatePipelineState fell back from a cold pruned PR key to an already-warm unpruned PR binary so
    // materialize_graphics links the warm unpruned PR immediately (0 ms stutter) and queues pruned compilation at
    // Upgrade.
    GplCache::PrKey upgrade_prk{};
    std::vector<GplCache::PrSlot::DeferredStage> retry_pr_stages;
    // A11: When a post-boot slot-86 graphics PSO stays lazy (`compile_at_create == false`), defer miss accounting and
    // manifest/post-boot PSO capture until `materialize_graphics` actually compiles/restores/links it on first draw,
    // so thousands of unused shader-group PSOs never saturate `pipeline-sched` or emit false miss warnings.
    bool post_boot_miss_pending = false;
    bool post_boot_captured = false;
    uint64_t post_boot_desc_hash = 0;
    uint32_t post_boot_root_key = 0;
    bool post_boot_pr_cold = false;
    bool post_boot_fs_cold = false;
    bool post_boot_pr_lazy = false;
    bool post_boot_fs_lazy = false;
    bool post_boot_sync_link = false;
    // Deferred monolithic graphics pipeline (used when stage_is_overridden(desc) is true so the driver performs
    // full cross-stage dead-output/arithmetic pruning while keeping undrawn PSOs at 0 ms compile and 0 VRAM).
    bool mono = false;
    bool mono_rect = false;
    uint64_t mono_desc_hash = 0;
    uint32_t mono_root_key = 0;
    std::shared_ptr<SavedGraphicsDesc> mono_desc;
    std::string mono_compile_name;
};

struct PipelineEntry::QuadMaskGfxInfo {
    bool is_gpl = false;
    // Generic pipeline uses fast GPL (prebuilt PR+FS); direct-buffer variant builds monolithically for overridden mesh
    // pipelines so NVIDIA performs full cross-stage dead-output/arithmetic pruning without stalling generic draws.
    bool mono_direct_override = false;
    bool mesh = false;
    std::shared_ptr<GplCache::PrSlot> pr_slot;
    std::shared_ptr<GplCache::FsSlot> fs_slot;
    GplCache::PrKey base_prk{};
    GplCache::FsKey base_fsk{};
    GplCache::FoKey base_fok{};
    VkPipeline vi_lib = VK_NULL_HANDLE;
    VkPipeline fo_lib = VK_NULL_HANDLE;
    VkPrimitiveTopology vi_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    std::vector<VertexInputElementDesc> input_elements;
    float min_sample_shading = 0.0f;
    std::shared_ptr<const std::vector<uint8_t>> ps_bytes; // same device-owned snapshot as quad-mask variants
    std::shared_ptr<const std::vector<uint8_t>> ms_bytes; // depth-only mesh bytecode for multi-draw folding
    // Non-GPL fallback (e.g. llvmpipe): full graphics pipeline desc snapshot.
    std::shared_ptr<SavedGraphicsDesc> non_gpl_desc;
    // Lock-free cache of `ctx->pipeline_is_native(e.pipeline)` populated on first `pipeline_draw_info()` (0 = unknown,
    // 1 = non-native, 2 = native-v1) so steady-state draws never take `VkDeviceContext::native_pipelines_mu_`.
    mutable std::atomic<uint8_t> native_abi_cached{0};
};

namespace pipeline_detail {

struct ComputeSidecar {
    uint32_t console_group[3] = {1, 1, 1};
    uint32_t root_key = 0;
    LaunchLayout launch = LaunchLayout::RootRegisters;
    bool reads_thread_counts = false;
    uint32_t wave_groups = 1; // stored after rt_use only when > 1 (older sidecars decode as 1)
    bool full_subgroups = false;
    uint32_t required_subgroup_size = 0;
    uint32_t program_id = 0;
    std::vector<std::pair<uint32_t, uint32_t>> specialisation;
    std::vector<RecordedLiteralSampler> samplers;
    std::vector<DeclaredBufferSlot> declared_buffer_slots;
    PgoStageRecipe pgo_recipe;
    PgoSpecFacts pgo_facts;
    PipelineRtUse rt_use = PipelineRtUse::Unknown;
    PipelineImageUse image_use = PipelineImageUse::Unknown;
    bool has_pgo_section = false;
    bool mem_access_known = false;
    bool has_global_store = true;
    bool all_addresses_from_descriptors = false;
    uint8_t sw_bvh_fallback = 0;
    bool native_abi = false; // tagged section "NABI" (native_binding_abi.h)
};

struct PrStageSidecar {
    VkShaderStageFlagBits stage = VK_SHADER_STAGE_VERTEX_BIT;
    bool full_subgroups = false;
    uint32_t required_subgroup_size = 0;
    uint32_t program_id = 0;
    uint64_t program_hash = 0;
    std::vector<std::pair<uint32_t, uint32_t>> specialisation;
    bool native_v1 = false; // tagged section "NABI" (stage mask; native_binding_abi.h)
};

struct PrSidecar {
    uint32_t root_key = 0;
    std::vector<StageElement> vs_inputs;
    std::vector<PrStageSidecar> stages;
    std::vector<RecordedLiteralSampler> samplers;
    std::vector<DeclaredBufferSlot> declared_buffer_slots;
    PgoStageRecipe pgo_recipe;
    PgoSpecFacts pgo_facts;
    PipelineRtUse rt_use = PipelineRtUse::Unknown;
    bool has_pgo_section = false;
    uint8_t sw_bvh_fallback = 0;
    bool all_addresses_from_descriptors = false;
};

struct FsSidecar {
    uint32_t program_id = 0;
    bool native_abi = false; // tagged section "NABI" (native_binding_abi.h)
    std::vector<std::pair<uint32_t, uint32_t>> specialisation;
    std::vector<RecordedLiteralSampler> samplers;
    std::vector<DeclaredBufferSlot> declared_buffer_slots;
    PgoStageRecipe pgo_recipe;
    PgoSpecFacts pgo_facts;
    PipelineRtUse rt_use = PipelineRtUse::Unknown;
    bool has_pgo_section = false;
    // The user interface words the pixel program loads (ProgramTranslation::input_words), stored after rt_use only
    // when known: sidecars written before it decode with has_input_words = false.
    bool has_input_words = false;
    InterfaceWords input_words;
    std::optional<InterfaceWords> stock_input_words; // the original interface of a replaced fragment program
    uint8_t sw_bvh_fallback = 0;
    bool all_addresses_from_descriptors = false;
};
struct MonoGfxStageSidecar {
    VkShaderStageFlagBits stage = VK_SHADER_STAGE_VERTEX_BIT;
    bool full_subgroups = false;
    uint32_t required_subgroup_size = 0;
    uint32_t program_id = 0;
    uint64_t program_hash = 0;
    std::vector<std::pair<uint32_t, uint32_t>> specialisation;
    bool native_v1 = false; // flag bit 8 (native_binding_abi.h)
};

struct MonoGfxSidecar {
    uint32_t root_key = 0;
    std::vector<StageElement> vs_inputs;
    std::vector<MonoGfxStageSidecar> stages;
    std::vector<RecordedLiteralSampler> samplers;
    std::vector<DeclaredBufferSlot> declared_buffer_slots;
    PgoStageRecipe ps_pgo_recipe;
    bool has_ps_pgo_recipe = false;
    PipelineRtUse rt_use = PipelineRtUse::Unknown;
    uint8_t sw_bvh_fallback = 0;
};

// The sidecar of a fragment library built from `t` (its program id, specialisation, buffer slots and input words).
FsSidecar fs_sidecar_of(const ProgramTranslation& t, std::vector<RecordedLiteralSampler> samplers,
                        PgoStageRecipe recipe, PgoSpecFacts facts, PipelineRtUse rt_use, bool has_pgo_section);

inline constexpr char kComputeManifestMagic[8] = {'V', 'K', 'X', '6', 'C', 'U', 'S', 'E'};
inline constexpr uint32_t kComputeManifestVersion = 1;
inline constexpr char kGplManifestMagic[8] = {'V', 'K', 'X', '6', 'G', 'U', 'S', 'E'};
inline constexpr char kGplPostBootPsoMagic[8] = {'V', 'K', 'X', '6', 'P', 'B', 'P', 'S'};
// Version 2 records only actually-drawn post-boot PSOs (invalidating v1 manifests polluted by undrawn
// CreatePipelineState shader-group PSOs that bloated NVIDIA driver VRAM by ~2 GiB at boot).
inline constexpr uint32_t kGplPostBootPsoVersion = 2;

struct GplPostBootPsoRecord {
    uint64_t desc_hash = 0;
    uint32_t root_key = 0;
    uint32_t reserved = 0;
};

struct ComputeManifestHeader {
    char magic[8];
    uint32_t version;
    uint32_t reserved;
};

inline constexpr char kGplStagesMagic[8] = {'V', 'K', 'X', '6', 'G', 'S', 'T', 'G'};
inline constexpr uint32_t kGplStagesVersion = 1;

// gpl_used_stages.bin record: a used library's console key and stage hashes (LibraryStages order; bit i of `present`
// set when stage i exists).
struct GplStagesRecord {
    uint64_t key_lo;
    uint64_t key_hi;
    uint64_t stage_hash[4];
    uint32_t kind; // 0 = PR, 1 = FS
    uint32_t present;
};

struct GplManifestRecord {
    uint64_t key_lo;
    uint64_t key_hi;
    uint32_t kind; // 0 = PR, 1 = FS
    uint32_t f0;   // PR: polygon_mode,         FS: has_ps
    uint32_t f1;   // PR: depth_clamp,          FS: samples
    uint32_t f2;   // PR: conservative_raster,  FS: sample_shading
    uint32_t f3;   // PR: patch_control_points, FS: min_sample_shading_bits
    uint32_t pad;
};

struct ScopedVkPipeline {
    VkDevice dev = VK_NULL_HANDLE;
    VkPipeline handle = VK_NULL_HANDLE;
    ScopedVkPipeline(VkDevice d, VkPipeline h) noexcept : dev(d), handle(h) {}
    ~ScopedVkPipeline() {
        if (handle != VK_NULL_HANDLE && dev != VK_NULL_HANDLE)
            vkDestroyPipeline(dev, handle, nullptr);
    }
    ScopedVkPipeline(const ScopedVkPipeline&) = delete;
    ScopedVkPipeline& operator=(const ScopedVkPipeline&) = delete;
    VkPipeline release() noexcept { return std::exchange(handle, VK_NULL_HANDLE); }
};

struct ContentBuild {
    GplCache& cache;
    StoreKey key;
    ContentBuild(GplCache& cache, StoreKey key) : cache(cache), key(key) {
        const prepare_stats::Scope timed(prepare_stats::Bucket::content_wait);
        std::unique_lock lock(cache.content_mu);
        cache.content_cv.wait(lock, [&] { return cache.building_content.insert(key).second; });
    }
    ~ContentBuild() {
        {
            std::lock_guard lock(cache.content_mu);
            cache.building_content.erase(key);
        }
        cache.content_cv.notify_all();
    }
    ContentBuild(const ContentBuild&) = delete;
    ContentBuild& operator=(const ContentBuild&) = delete;
};

struct ComputeBuildOutcome {
    VkPipeline pipeline = VK_NULL_HANDLE;
    uint32_t console_group[3] = {1, 1, 1};
    uint32_t root_key = 0;
    LaunchLayout launch = LaunchLayout::RootRegisters;
    bool native_abi = false;
    bool reads_thread_counts = false;
    bool has_global_store = true;
    bool all_addresses_from_descriptors = false;
    uint32_t wave_groups = 1;
    uint64_t resident_bytes = 0;
    bool in_cache = false;
    bool persisted = false;
    uint64_t code_hash = 0;
    uint64_t spec_hash = 0;
    std::vector<DeclaredBufferSlot> declared_buffer_slots;
    PgoStageRecipe pgo_recipe;
    bool pgo_known = false;
    PipelineRtUse rt_use = PipelineRtUse::Unknown;
    PipelineImageUse image_use = PipelineImageUse::Unknown;
    std::string refusal;
};

bool decode_translated_root_signature_blob(const void* data, size_t size, RootLayout& out);
// Filters `bounded_table_uav_slots(own)` to only the descriptor-table UAV slots actually referenced by the stage's
// FSSM XBSC_UsedResourceInfo table. Falls back conservatively to `bounded_table_uav_slots(own)` when FSSM is absent
// or cannot be decoded, and preserves full root-signature UAV ranges for any dynamically-indexed table parameter.
TableUavSlots filter_stage_table_uav_slots(const RootLayout& own, const void* dxbc, size_t dxbc_size,
                                           uint32_t payload_index, bool& out_unbounded,
                                           bool* out_table_unbounded = nullptr);
std::shared_ptr<SavedGraphicsDesc> make_saved_graphics_desc(const GraphicsPipelineDesc& desc);
GFX_MS_ABI uint32_t pso_release(XsPipelineState* self);
std::string program_identity(const char* stage, const ShaderProgramRef& p);
XsPipelineState* new_pso(XsDevice* dev, std::shared_ptr<PipelineEntry> entry, void* root);
std::shared_ptr<PipelineEntry> find_or_add(XsDevice* dev, uint64_t hash, bool compute, const std::string& canonical);
// The device's library cache, made on first use (under pso_mutex; find_or_add makes it under the lock it holds).
GplCache& ensure_gpl_cache(XsDevice* dev);
PipelineRtUse spirv_uses_ray_query(const std::vector<uint32_t>& words) noexcept;
PipelineImageUse spirv_uses_images(const std::vector<uint32_t>& words) noexcept;
void guard_sw_bvh_fallback_under_elision(VkDeviceContext* ctx, uint8_t sw_bvh_fallback, uint64_t prog_hash,
                                         uint32_t prog_id, const char* stage);
uint64_t mix2(uint64_t h, uint64_t v) noexcept;
inline constexpr uint64_t kStoreKindComputeBatchedLoTag = 0x4241544348435331ull;
// `hi` keyed apart for a program a code patch record names (code_patches/code_patch_table.h); 0 names none.
uint64_t mix_code_patches(uint64_t hi, uint64_t program) noexcept;
StoreKey store_key_compute(uint64_t hash, uint64_t size) noexcept;
StoreKey store_key_compute_batched(uint64_t hash, uint64_t size) noexcept;
uint64_t mix2_buffer_meta_facts(uint64_t hi, uint64_t domain, const std::vector<BufferMetaFact>& facts) noexcept;
uint64_t mix2_image_meta_facts(uint64_t hi, uint64_t domain, const std::vector<ImageMetaFact>& facts) noexcept;
uint64_t mix2_user_data_const_facts(uint64_t hi, uint64_t domain, const std::vector<UserDataConstFact>& facts) noexcept;
StoreKey store_key_compute_with_facts(uint64_t hash, uint64_t size, const PgoSpecFacts& facts) noexcept;
bool is_full_precision_vk_format(VkFormat fmt) noexcept;
GplCache::PrKey make_pr_key(const GraphicsPipelineDesc& desc) noexcept;
bool blends_dual_source(const GraphicsPipelineDesc& desc) noexcept;
uint8_t full_precision_rt_mask(const GraphicsPipelineDesc& desc) noexcept;
GplCache::FsKey make_fs_key(const GraphicsPipelineDesc& desc) noexcept;
GplCache::FoKey make_fo_key(const VkDeviceContext& ctx, const GraphicsPipelineDesc& desc) noexcept;
StoreKey store_key_pr(const GplCache::PrKey& k) noexcept;
StoreKey store_key_fs(const GplCache::FsKey& k) noexcept;
StoreKey store_key_mono_gfx(const GraphicsPipelineDesc& desc, uint64_t desc_hash, uint32_t root_key,
                            bool depth_clip_enable_ext, uint32_t eds3_fo_mask) noexcept;
bool stage_is_overridden(const GraphicsPipelineDesc& desc) noexcept;
// Overridden mesh pipelines compile monolithically (deferred + PipelineBinaryStore cached) so the driver prunes dead
// mesh outputs, unused components, and dead MS arithmetic across the MS<->PS boundary (eliminating the Blackwell
// per-CTA ISBE occupancy cliff and enabling paired StorageInputOutput16 interfaces), while VS+PS pipelines stay on
// fast GPL and preserve their independent stage-override cache lifecycle.
bool uses_monolithic_override(const GraphicsPipelineDesc& desc) noexcept;
bool mono_gfx_can_use_alias(const GraphicsPipelineDesc& desc) noexcept;
// Dead-export pruning (d3d12_pipelines_link.cpp; unconditionally ON unless shader overrides are active).
bool prune_dead_exports_enabled() noexcept;
void set_prune_dead_exports_for_test(int state) noexcept; // -1 = default (on unless shader_override), 0 = off, 1 = on
// The user interface words the fragment library of `fsk` loads (none without a pixel program): its slot's, else its
// stored sidecar's, else its pixel program's translation (which upgrades a stored sidecar lacking them); false: none
// of these states them.
bool pixel_input_words(XsDevice* dev, const GplCache::FsKey& fsk, const ShaderProgramRef& ps, InterfaceWords& out,
                       bool allow_translate = true);
bool has_stored_fs_alias(XsDevice* dev, const GraphicsPipelineDesc& desc);
// Sets prk's live output set from the pipeline's pixel program (generic when off, with HS/DS/GS, or untranslatable).
void link_live_outputs(XsDevice* dev, const GraphicsPipelineDesc& desc, GplCache::PrKey& prk,
                       bool allow_translate = true);
// Read-only lookup of a fragment library's interface words (or stock interface words for an overridden PS) from the
// in-memory FsSlot or active/reusable/base store sidecars, without promoting aliases or translating.
bool stored_pixel_input_words_readonly(XsDevice* dev, const GplCache::FsKey& fsk, InterfaceWords& out,
                                       bool stock = false);
// Translates (or reads from cache) a pixel program's interface words and stock words into gpl.fs.
bool resolve_pixel_input_words_pair(XsDevice* dev, const GplCache::FsKey& fsk, const ShaderProgramRef& ps,
                                    bool allow_translate, InterfaceWords& out_live, InterfaceWords& out_stock);
// When dead-export pruning is enabled but a scoped shader override suppressed it for `desc`, computes the pruned PR
// StoreKey an un-overridden run would have recorded in gpl_used_pruned.bin (returns false otherwise).
bool stock_pruned_pr_key(XsDevice* dev, const GraphicsPipelineDesc& desc, bool allow_translate, StoreKey& out);
// Whether a fragment library of `fsk` other than the base one link_live_outputs read (a PGO-specialized or the
// quad-sample-mask variant) loads only words a (possibly pruned) `prk` writes.
bool fragment_reads_within(XsDevice* dev, const GplCache::PrKey& prk, const GplCache::FsKey& fsk,
                           const ShaderProgramRef& ps);
// Stores the input words of `t` in the sidecar of fragment library content key `ckey` unless it already states exactly
// those: the first form looks the sidecar up, the second takes the one the caller decoded (and updates it).
void upgrade_fs_sidecar_input_words(XsDevice* dev, const StoreKey& ckey, const ProgramTranslation& t);
void upgrade_fs_sidecar_input_words(XsDevice* dev, const StoreKey& ckey, FsSidecar& sc, const ProgramTranslation& t);
StoreKey alias_key_for(const StoreKey& console_key, uint64_t translator_version) noexcept;
// The subgroup size a graphics stage asks for: mesh and pixel translations carry one (translation.cpp asks for 32 where
// the driver's default subgroup is wider, as RADV's 64), every other stage runs at the driver's size.
inline uint32_t graphics_required_subgroup(ProgramStage stage, const ProgramTranslation& t) noexcept {
    return stage == ProgramStage::Mesh || stage == ProgramStage::Pixel ? t.required_subgroup_size : 0;
}
// The alias of a graphics library (PR or FS console key): alias_key_for, plus the device's VRS mode when on.
StoreKey library_alias_key(const StoreKey& library_key, uint64_t translator_version, bool vrs) noexcept;

struct PipelineAliases {
    StoreKey active, reusable;

    bool warm(PipelineBinaryStore& store, StoreKey* out_content = nullptr, bool* out_promoted = nullptr) const;
    bool warm_sidecar(PipelineBinaryStore& store, std::vector<uint8_t>& out_sidecar,
                      bool* out_promoted = nullptr) const;
    bool lookup_sidecar_readonly(const PipelineBinaryStore& store, std::vector<uint8_t>& out_sidecar) const;
    bool put(PipelineBinaryStore& store, const StoreKey& content) const;
};

inline uint64_t store_active_epoch_version(const GfxRuntimeConfig& cfg) noexcept {
    if (cfg.vk.diag.shader_override && cfg.vk.diag.shader_override_scoped && cfg.base_translator_version != 0)
        return cfg.base_translator_version;
    return cfg.translator_version;
}
uint64_t stage_override_digest(uint64_t stage_hash, bool batched = false) noexcept;
StoreKey prewarm_compute_alias_key(const StoreKey& key, uint64_t xlat_ver) noexcept;
PipelineAliases compute_aliases(const StoreKey& key, uint64_t hash, bool batched = false) noexcept;
LibraryStages pr_library_stages(const GplCache::PrKey& prk) noexcept;
LibraryStages fs_library_stages(const GplCache::FsKey& fsk) noexcept;
// The aliases of a graphics library (PR or FS console key) whose stages are `stages`: pr_aliases and fs_aliases are
// this, so prewarm, holding only a used record and its stored stages, derives exactly the keys a draw looks up.
PipelineAliases library_aliases(const StoreKey& key, const LibraryStages& stages, bool vrs,
                                bool batched = false) noexcept;
// True when a scoped shader override replaces one of `stages` (the library's aliases then depend on its stages).
bool library_has_scoped_override(const LibraryStages& stages) noexcept;
PipelineAliases pr_aliases(const GplCache::PrKey& prk, bool vrs) noexcept;
PipelineAliases fs_aliases(const GplCache::FsKey& fsk, bool vrs) noexcept;
PipelineAliases mono_gfx_aliases(const GraphicsPipelineDesc& desc, const StoreKey& skey, bool vrs) noexcept;

StoreKey content_key_compute(const ProgramTranslation& t, const std::vector<RecordedLiteralSampler>& samplers,
                             const PgoSpecFacts* spec_facts = nullptr) noexcept;
StoreKey driver_binary_key_compute(const ProgramTranslation& t) noexcept;
StoreKey content_key_pr(const GplCache::PrKey& prk, const GplPreRasterDesc& prd, uint32_t root_key,
                        const std::vector<StageElement>& vs_inputs, const std::vector<RecordedLiteralSampler>& samplers,
                        bool vrs) noexcept;
StoreKey driver_binary_key_pr(const GplPreRasterDesc& prd, bool vrs) noexcept;
StoreKey content_key_fs(const GplCache::FsKey& fsk, const ProgramTranslation& tps,
                        const std::vector<RecordedLiteralSampler>& samplers, bool vrs) noexcept;
StoreKey content_key_mono_gfx(const HeapGraphicsPipeline& p, const VkDeviceContext& ctx, uint32_t root_key,
                              const std::vector<StageElement>& vs_inputs,
                              const std::vector<RecordedLiteralSampler>& samplers) noexcept;
void merge_declared_buffer_slots(std::vector<DeclaredBufferSlot>& dst, const std::vector<DeclaredBufferSlot>& src);
void write_image_class_facts(SidecarWriter& w, const std::vector<ImageClassFact>& list);
bool read_image_class_facts(SidecarReader& r, std::vector<ImageClassFact>& list);
void write_buffer_meta_facts(SidecarWriter& w, const std::vector<BufferMetaFact>& list);
bool read_buffer_meta_facts(SidecarReader& r, std::vector<BufferMetaFact>& list);
void write_image_meta_facts(SidecarWriter& w, const std::vector<ImageMetaFact>& list);
bool read_image_meta_facts(SidecarReader& r, std::vector<ImageMetaFact>& list);
void write_user_data_const_facts(SidecarWriter& w, const std::vector<UserDataConstFact>& list);
bool read_user_data_const_facts(SidecarReader& r, std::vector<UserDataConstFact>& list);
PgoStageRecipe recipe_from_translation(const ProgramTranslation& t);
void encode_compute_sidecar(const ComputeSidecar& s, SidecarWriter& w);
bool decode_compute_sidecar(const std::vector<uint8_t>& buf, ComputeSidecar& s);
void encode_pr_sidecar(const PrSidecar& s, SidecarWriter& w);
bool decode_pr_sidecar(const std::vector<uint8_t>& buf, PrSidecar& s);
void encode_fs_sidecar(const FsSidecar& s, SidecarWriter& w);
bool decode_fs_sidecar(const std::vector<uint8_t>& buf, FsSidecar& s);
void encode_mono_gfx_sidecar(const MonoGfxSidecar& s, SidecarWriter& w);
bool decode_mono_gfx_sidecar(const std::vector<uint8_t>& buf, MonoGfxSidecar& s);
bool upgrade_fs_sidecar_pgo(PipelineBinaryStore& store, const StoreKey& ckey, FsSidecar& sc, PgoStageRecipe recipe,
                            const std::vector<PipelineBinaryBlob>& blobs);
void vertex_input_for(const std::vector<VertexInputElementDesc>& input_elements,
                      const std::vector<StageElement>& vs_inputs,
                      std::vector<VkVertexInputBindingDescription>& bindings,
                      std::vector<VkVertexInputAttributeDescription>& attributes, uint32_t& bindings_used,
                      std::string& why);
void record_restore_failure(XsDevice* dev, const char* kind, const std::string& id, const std::string& reason);
uint64_t estimate_binary_bytes(const std::vector<PipelineBinaryBlob>& blobs) noexcept;
void record_compute_manifest(XsDevice* dev, const StoreKey& key);
void record_gpl_manifest(XsDevice* dev, const GplManifestRecord& rec);
void record_gpl_manifest_pr(XsDevice* dev, const GplCache::PrSlot& slot);
void record_gpl_manifest_fs(XsDevice* dev, const GplCache::FsSlot& slot);
void record_gpl_post_boot_pso(XsDevice* dev, uint64_t desc_hash, uint32_t root_key);
bool try_claim_prewarmed(XsDevice* dev, const StoreKey& key, GplCache::PrewarmedCompute& out, bool wait_if_in_flight);
// Library claims take the alias the caller would restore from (pr_aliases / fs_aliases active): a library prewarmed
// from another alias (another override state) is destroyed, never handed out.
bool try_claim_prewarmed_pr(XsDevice* dev, const StoreKey& key, const StoreKey& alias_key, GplCache::PrewarmedPr& out,
                            bool wait_if_in_flight);
bool try_claim_prewarmed_fs(XsDevice* dev, const StoreKey& key, const StoreKey& alias_key, GplCache::PrewarmedFs& out,
                            bool wait_if_in_flight);
void refused_at_creation(PipelineEntry& e, uint64_t rip);
void capture_pr_deferred_stages(GplCache::PrSlot& slot, const GraphicsPipelineDesc& desc, bool mesh);
std::shared_ptr<const std::vector<uint8_t>> retain_ps_bytecode(GplCache& gpl, const ShaderProgramRef& ps);

inline constexpr char kNamePso[] = "ID3D12PipelineState_Xbox";

struct GraphicsBuildTiming {
    std::chrono::steady_clock::duration xlat{};
    std::chrono::steady_clock::duration driver{};
    std::chrono::steady_clock::duration save{};
    uint64_t code_hash = 0;
    uint64_t spec_hash = 0;
    bool in_cache = false;
};

struct MonoGraphicsOutcome {
    bool ok = false;
    bool restored = false;
    bool in_cache = false;
    bool persisted = false;
};

std::shared_ptr<GplCache::PrSlot>
get_or_init_deferred_pr_slot(XsDevice* dev, const GplCache::PrKey& prk, const std::string& identity,
                             const std::vector<GplCache::PrSlot::DeferredStage>& stages);
MonoGraphicsOutcome build_or_restore_mono_graphics(XsDevice* dev, PipelineEntry& entry,
                                                   const GraphicsPipelineDesc& desc, uint64_t desc_hash,
                                                   uint32_t root_key, bool mesh, bool rect,
                                                   VkPrimitiveTopology vi_topology, std::string_view compile_name,
                                                   bool is_deferred, GraphicsBuildTiming& timing);
VkPipeline build_or_get_vi_lib(XsDevice* dev, VkPrimitiveTopology topology,
                               const std::vector<VertexInputElementDesc>& input_elements,
                               const std::vector<StageElement>& vs_inputs, uint32_t& out_bindings, std::string& why);
void ensure_pr_lib(XsDevice* dev, GplCache::PrSlot& slot);
void ensure_fs_lib(XsDevice* dev, GplCache::FsSlot& slot);
void enqueue_pruned_pr_upgrade(XsDevice* dev, std::shared_ptr<GplCache::PrSlot> pruned_pr);
void materialize_graphics(XsDevice* dev, PipelineEntry& entry);
inline uint64_t graphics_entry_key(uint64_t desc_hash, uint32_t root_key, bool allow_prune) noexcept {
    // Replay may build the same description with both the pruned and generic PR libraries.
    const uint64_t variant = allow_prune ? 0 : 0x554e5052554e4544ull;
    return desc_hash ^ (uint64_t(root_key) * 0x9E3779B97F4A7C15ull) ^ variant;
}

struct GraphicsBuildMissInfo {
    bool newly_built = false;
    bool pr_cold_compile = false;
    bool fs_cold_compile = false;
    bool pr_lazy_restore = false;
    bool fs_lazy_restore = false;
    bool non_gpl_compile = false;
    bool sync_link = false;
};
void record_post_boot_graphics_pso_miss(XsDevice* dev, const PipelineEntry& entry, uint64_t desc_hash,
                                        uint32_t root_key, bool captured, bool scheduled, uint64_t rip,
                                        const GraphicsBuildMissInfo& miss);

void build_graphics_gpl(XsDevice* dev, const std::shared_ptr<PipelineEntry>& entry, const GraphicsPipelineDesc& desc,
                        uint64_t rip, bool record, std::string_view compile_name, bool allow_prune, bool mesh,
                        bool rect, GraphicsBuildTiming& timing, GraphicsBuildMissInfo* out_miss);
std::shared_ptr<PipelineEntry> build_graphics(XsDevice* dev, const GraphicsPipelineDesc& desc, uint64_t rip,
                                              bool record = false, std::string_view compile_name = {},
                                              uint64_t* out_desc_hash = nullptr, bool allow_prune = true,
                                              GraphicsBuildMissInfo* out_miss = nullptr);

inline void ensure_store_active_epoch(XsDevice* dev) noexcept {
    if (!dev || !dev->ctx)
        return;
    if (PipelineBinaryStore* store = dev->ctx->binary_store()) {
        const uint64_t ver = store_active_epoch_version(runtime_config());
        if (ver != 0 && store->active_epoch() != ver)
            store->set_active_epoch(ver);
    }
}

ComputeBuildOutcome compile_or_restore_compute(XsDevice* dev, uint64_t prog_hash, const void* guest_ptr,
                                               uint64_t prog_size, const std::string& identity,
                                               std::string_view compile_name, bool allow_prewarm,
                                               std::chrono::steady_clock::duration& t_driver,
                                               bool record_pgo_sidecar = false, bool skip_restore = false);
void prepare_compute_once(XsDevice* dev, PipelineEntry& entry);
void enqueue_compute_prepare(XsDevice* dev, std::shared_ptr<PipelineEntry> entry);
std::shared_ptr<PipelineEntry> create_lazy_compute(XsDevice* dev, const ComputePipelineDesc& desc, uint64_t rip);
void materialize_compute(XsDevice* dev, std::shared_ptr<PipelineEntry> entry);
void maybe_switch_scheduler_to_play_on_present(XsDevice* dev) noexcept;
std::shared_ptr<PipelineEntry> build_compute_prebuild(XsDevice* dev, const ComputePipelineDesc& desc,
                                                      std::string_view compile_name);

void pgo_register_compute_pso(XsDevice* dev, const PipelineEntry* entry, uint64_t cs_hash, const void* guest_ptr,
                              uint64_t cs_size, const std::string& identity, const PgoStageRecipe& recipe,
                              bool pgo_known, const StoreKey& alias_key);
void pgo_update_compute_recipe(XsDevice* dev, const PipelineEntry* entry, const PgoStageRecipe& recipe, bool pgo_known);
void pgo_register_graphics_gpl_pso(XsDevice* dev, const PipelineEntry* entry, const GraphicsPipelineDesc& desc,
                                   const GplCache::PrKey& prk, const GplCache::FsKey& fsk,
                                   std::shared_ptr<GplCache::PrSlot> pr_slot, std::shared_ptr<GplCache::FsSlot> fs_slot,
                                   VkPipeline vi_lib, VkPipeline fo_lib, bool mesh, const PgoStageRecipe& ps_recipe,
                                   bool pgo_known, const StoreKey& fs_alias_key);
// `pr_slot`: the pre-rasterisation library the pipeline linked (it replaces the record's when they differ).
void pgo_update_graphics_gpl_pso(XsDevice* dev, const PipelineEntry* entry, VkPipeline vi_lib,
                                 const std::shared_ptr<GplCache::PrSlot>& pr_slot, const PgoStageRecipe& ps_recipe,
                                 bool pgo_known);
void pgo_register_graphics_non_gpl_pso(XsDevice* dev, const PipelineEntry* entry, const GraphicsPipelineDesc& desc,
                                       bool mesh, bool rect_list, const PgoStageRecipe& ps_recipe);
// Unified direct-buffer (cbv_ubo / buf_ssbo) translation, capability checks, content-key computation, and sidecar
// construction shared across runtime cold builds, offline prebuild, and alias rebinding so keys, guards, and sidecars
// cannot drift.

// Shared tiny sentinel content record in PipelineBinaryStore for monolithic direct-buffer pipelines whose stages
// translated cleanly with zero eligible direct-buffer slots (so generic `e.pipeline` is already optimal, while on GPL
// devices generic `e.pipeline` has no mono `gen_akey` to alias to). Stored as a real minimal content entry so
// `contains_alias`, `ensure_alias` / `PipelineAliases::warm`, and `PipelineBinaryStore::compact` all preserve and
// promote sentinel aliases natively with zero store-format changes.
inline constexpr StoreKey kDirectNoSlotsSentinelKey{0x4e4f444952454354ull, 0x534c4f5453454e54ull}; // "NODIRECTSLOTSENT"

inline bool record_direct_no_slots_sentinel(PipelineBinaryStore* store, const PipelineAliases& direct) {
    if (!store)
        return false;
    if (!store->contains(kDirectNoSlotsSentinelKey)) {
        PipelineBinaryBlob marker{};
        marker.key_size = 4;
        marker.key[0] = 'N';
        marker.key[1] = 'O';
        marker.key[2] = 'D';
        marker.key[3] = 'B';
        marker.data = {0u};
        if (!store->put(kDirectNoSlotsSentinelKey, nullptr, 0, {marker}, false))
            return false;
    }
    return direct.put(*store, kDirectNoSlotsSentinelKey);
}

inline bool is_direct_no_slots_sentinel(const PipelineBinaryStore* store, const StoreKey& direct_akey) noexcept {
    StoreKey target{};
    return store && store->alias_target(direct_akey, target) && target == kDirectNoSlotsSentinelKey;
}

struct QsmFsBuildOutcome {
    VkPipeline lib = VK_NULL_HANDLE; // non-null iff keep_lib && ok
    bool ok = false;
    bool in_cache = false;
    bool persisted = false;
    bool has_input_words = false;
    InterfaceWords input_words{};
    std::vector<DeclaredBufferSlot> declared_buffer_slots;
    PipelineRtUse rt_use = PipelineRtUse::NoRt;
    bool all_addresses_from_descriptors = false;
    std::string refusal;
};

QsmFsBuildOutcome build_or_restore_qsm_fs(XsDevice* dev, const GplCache::FsKey& fsk, const void* ps_ptr, uint64_t ps_sz,
                                          float min_sample_shading, const std::string& qsm_id, bool try_prewarm,
                                          bool keep_lib);

void pgo_stop_workers(XsDevice* dev);
void pgo_destroy_state(XsDevice* dev);
void report_pipeline_worker_exception(const char* worker, const std::string& identity, const char* why) noexcept;
void prebuild_device_utility_pipelines(VkDeviceContext* ctx);

} // namespace pipeline_detail

bool transcode_nvidia_nvdict_blobs_for_test(vk_detail::NvdictState& state, std::vector<PipelineBinaryBlob>& blobs);
void free_nvdict_state_for_test(vk_detail::NvdictState& state);

// True iff every live memory address in all active stages of `com_pso` was proven by Translator v2 to come from host
// descriptors/tables/code (zero RangeTable lookups, zero raw pointer chasing). Conservative default: false.
bool pipeline_all_addresses_from_descriptors(const void* com_pso) noexcept;

} // namespace host::gfx
