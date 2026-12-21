#include "xlat/heap_trace.h"
#include "gfx/prepare_stats.h"
#include "gfx/vk_census.h"
#include <zstd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "diag/diag.h"
#include "gfx/desc/pipeline_desc.h"
#include "gfx/descriptor_guard.h"
#include "gfx/memory/heavy_compile_lock.h"
#include "gfx/root_binding.h"
#include "gfx/vk_backend.h"
#include "census/spv_census.h"

namespace host::gfx {
void dump_pipeline_exec_stats(VkDevice device, VkPipeline pipe, uint64_t hash); // DIAGNOSTIC (perf-frametime)


namespace {

constexpr uint32_t kNvidiaVendorId = 0x10deu;
constexpr uint32_t kZstdFrameMagic = 0xFD2FB528u;
constexpr uint32_t kZstdDictMagic = 0xEC30A437u;
constexpr uint32_t kMaxNvidiaUncompressedBytes = 256u * 1024u * 1024u;

bool is_nvdict_key(const PipelineBinaryBlob& b) noexcept {
    for (uint32_t i = 0; i + 8 <= b.key_size; ++i)
        if (std::memcmp(b.key + i, "_NVDICT_", 8) == 0)
            return true;
    return false;
}

uint32_t read_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof v);
    return v;
}

// The graphics pipeline libraries' dynamic state. The fragment shading rate (last) belongs to both the
// pre-rasterisation and the fragment-shader state, and is declared only where VRS is on (VkDeviceContext::vrs).
constexpr VkDynamicState kPreRasterDyns[] = {
    VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT,
    VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT,
    VK_DYNAMIC_STATE_CULL_MODE,
    VK_DYNAMIC_STATE_FRONT_FACE,
    VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE,
    VK_DYNAMIC_STATE_DEPTH_BIAS,
    VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE,
    VK_DYNAMIC_STATE_FRAGMENT_SHADING_RATE_KHR,
};
constexpr VkDynamicState kFragmentShaderDyns[] = {
    VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,
    VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
    VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,
    VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE,
    VK_DYNAMIC_STATE_DEPTH_BOUNDS,
    VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,
    VK_DYNAMIC_STATE_STENCIL_OP,
    VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
    VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
    VK_DYNAMIC_STATE_STENCIL_REFERENCE,
    VK_DYNAMIC_STATE_FRAGMENT_SHADING_RATE_KHR,
};
template <size_t N>
VkPipelineDynamicStateCreateInfo library_dynamic_state(const VkDynamicState (&states)[N], bool vrs) noexcept {
    VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dyn.dynamicStateCount = uint32_t(vrs ? N : N - 1);
    dyn.pDynamicStates = states;
    return dyn;
}

struct ZstdDDictDeleter {
    void operator()(ZSTD_DDict* d) const noexcept {
        if (d)
            ZSTD_freeDDict(d);
    }
};
using SharedDDict = std::shared_ptr<const ZSTD_DDict>;

struct NvdictCache {
    std::unordered_map<uint32_t, SharedDDict> by_id;
};

struct ThreadLocalZstdCtx {
    ZSTD_DCtx* dctx = nullptr;
    ZSTD_CCtx* cctx = nullptr;
    ~ThreadLocalZstdCtx() {
        if (dctx)
            ZSTD_freeDCtx(dctx);
        if (cctx)
            ZSTD_freeCCtx(cctx);
    }
};

SharedDDict lookup_or_create_nvdict(vk_detail::NvdictState& state, uint32_t dict_id, const uint8_t* data, size_t size) {
    {
        std::lock_guard<std::mutex> lk(state.mutex);
        if (auto* cache = static_cast<NvdictCache*>(state.ddict)) {
            if (const auto it = cache->by_id.find(dict_id); it != cache->by_id.end())
                return it->second;
        }
    }
    // Build the immutable ZSTD_DDict outside state.mutex so parallel workers never serialize on dictionary setup.
    SharedDDict created(ZSTD_createDDict(data, size), ZstdDDictDeleter{});
    if (!created)
        return {};
    std::lock_guard<std::mutex> lk(state.mutex);
    auto* cache = static_cast<NvdictCache*>(state.ddict);
    if (!cache) {
        cache = new NvdictCache();
        state.ddict = cache;
    }
    auto [it, inserted] = cache->by_id.emplace(dict_id, created);
    state.id = dict_id;
    return it->second;
}

void free_nvdict_state_impl(vk_detail::NvdictState& state) {
    NvdictCache* cache = nullptr;
    {
        std::lock_guard<std::mutex> lk(state.mutex);
        cache = static_cast<NvdictCache*>(state.ddict);
        state.ddict = nullptr;
        state.id = 0;
    }
    delete cache;
}

bool transcode_nvidia_nvdict_blobs_impl(vk_detail::NvdictState& state, std::vector<PipelineBinaryBlob>& out) {
    int dict_idx = -1;
    int dict_count = 0;
    for (size_t i = 0; i < out.size(); ++i)
        if (is_nvdict_key(out[i])) {
            dict_idx = int(i);
            ++dict_count;
        }
    if (dict_count == 0)
        return true;

    auto fail_unhandled = [&](const char* reason) -> bool {
        state.unhandled.fetch_add(1, std::memory_order_relaxed);
        if (!state.unhandled_logged.exchange(true, std::memory_order_relaxed))
            DIAG(gpu_degraded, "type=nvdict_unhandled reason=%s", reason);
        // Never persist broken _NVDICT_ blobs that the driver will reject with VK_PIPELINE_COMPILE_REQUIRED on
        // restore; drop the captured blobs so callers skip storing them.
        out.clear();
        return false;
    };

    if (dict_count != 1 || out.size() < 2)
        return fail_unhandled("unexpected _NVDICT_ blob count");

    const PipelineBinaryBlob& db = out[size_t(dict_idx)];
    if (db.data.size() < 8 || read_u32_le(db.data.data()) != kZstdDictMagic)
        return fail_unhandled("missing Zstd dictionary magic");

    const uint32_t dict_id = read_u32_le(db.data.data() + 4);
    if (dict_id == 0)
        return fail_unhandled("zero Zstd dictionary id");

    const SharedDDict ddict = lookup_or_create_nvdict(state, dict_id, db.data.data(), db.data.size());
    if (!ddict)
        return fail_unhandled("ZSTD_createDDict failed");

    thread_local ThreadLocalZstdCtx tl_zstd;
    if (!tl_zstd.dctx)
        tl_zstd.dctx = ZSTD_createDCtx();
    if (!tl_zstd.dctx)
        return fail_unhandled("ZSTD_createDCtx failed");
    if (!tl_zstd.cctx)
        tl_zstd.cctx = ZSTD_createCCtx();
    if (!tl_zstd.cctx)
        return fail_unhandled("ZSTD_createCCtx failed");

    std::vector<PipelineBinaryBlob> transcoded;
    transcoded.reserve(out.size() - 1);
    std::vector<uint8_t> raw;
    for (size_t i = 0; i < out.size(); ++i) {
        if (int(i) == dict_idx)
            continue;
        const PipelineBinaryBlob& sb = out[i];
        if (sb.data.size() < 12 || read_u32_le(sb.data.data() + 4) != kZstdFrameMagic)
            return fail_unhandled("missing Zstd frame magic at +4");
        const uint32_t ulen = read_u32_le(sb.data.data());
        const uint8_t* frame = sb.data.data() + 4;
        const size_t frame_sz = sb.data.size() - 4;
        const uint32_t frame_did = ZSTD_getDictID_fromFrame(frame, frame_sz);
        const unsigned long long fcs = ZSTD_getFrameContentSize(frame, frame_sz);
        if (ulen == 0 || ulen > kMaxNvidiaUncompressedBytes || fcs != uint64_t(ulen) ||
            (frame_did != 0 && frame_did != dict_id))
            return fail_unhandled("length prefix or dictionary id mismatch");
        if (frame_did == 0) {
            // Pipeline compiled just before dictionary training finished: shader blob is already
            // dictionary-free even though vkCreatePipelineBinariesKHR attached _NVDICT_. Keep as-is and
            // drop _NVDICT_.
            transcoded.push_back(sb);
            continue;
        }
        raw.resize(ulen);
        const size_t dr =
            ZSTD_decompress_usingDDict(tl_zstd.dctx, raw.data(), raw.size(), frame, frame_sz, ddict.get());
        if (ZSTD_isError(dr) || dr != ulen)
            return fail_unhandled("ZSTD_decompress_usingDDict failed");
        const size_t bound = ZSTD_compressBound(raw.size());
        PipelineBinaryBlob nb{};
        nb.key_size = sb.key_size;
        std::memcpy(nb.key, sb.key, sb.key_size);
        nb.data.resize(4 + bound);
        std::memcpy(nb.data.data(), &ulen, 4);
        const size_t cr = ZSTD_compressCCtx(tl_zstd.cctx, nb.data.data() + 4, bound, raw.data(), raw.size(), 1);
        if (ZSTD_isError(cr) || cr == 0)
            return fail_unhandled("ZSTD_compressCCtx failed");
        nb.data.resize(4 + cr);
        transcoded.push_back(std::move(nb));
    }
    out = std::move(transcoded);
    state.transcoded.fetch_add(1, std::memory_order_relaxed);
    return true;
}

} // namespace

bool transcode_nvidia_nvdict_blobs_for_test(vk_detail::NvdictState& state, std::vector<PipelineBinaryBlob>& blobs) {
    return transcode_nvidia_nvdict_blobs_impl(state, blobs);
}

void free_nvdict_state_for_test(vk_detail::NvdictState& state) {
    free_nvdict_state_impl(state);
}

void VkDeviceContext::free_nvdict_cache() {
    free_nvdict_state_impl(nvdict_);
}

void VkDeviceContext::load_pipeline_cache(const std::string& path) {
    // Check our header and the Vulkan driver's device/UUID header before reading a multi-hundred-MB cache body: a
    // cache from another device or driver is ignored without reading the rest of the file.
    constexpr size_t kHdr = sizeof kPipelineCacheHeader;
    std::vector<char> data;
    if (std::FILE* f = path.empty() ? nullptr : std::fopen(path.c_str(), "rb")) {
        char head[kHdr + sizeof(VkPipelineCacheHeaderVersionOne)]{};
        const size_t got = std::fread(head, 1, sizeof head, f);
        bool match = got == sizeof head && std::memcmp(head, kPipelineCacheHeader, kHdr) == 0;
        if (match) {
            VkPipelineCacheHeaderVersionOne vh{};
            std::memcpy(&vh, head + kHdr, sizeof vh);
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(phys_, &props);
            match = vh.headerSize >= sizeof vh && vh.headerVersion == VK_PIPELINE_CACHE_HEADER_VERSION_ONE &&
                    vh.vendorID == props.vendorID && vh.deviceID == props.deviceID &&
                    std::memcmp(vh.pipelineCacheUUID, props.pipelineCacheUUID, VK_UUID_SIZE) == 0;
        }
        // The size comes from the file system, not ftell: its long is 32 bits on Windows and the body can pass 2 GiB.
        std::error_code ec;
        const uint64_t n = match ? std::filesystem::file_size(path, ec) : 0;
        if (!ec && n > kHdr && std::fseek(f, static_cast<long>(kHdr), SEEK_SET) == 0) {
            data.resize(size_t(n - kHdr));
            data.resize(std::fread(data.data(), 1, data.size(), f));
        }
        std::fclose(f);
    }
    VkPipelineCacheCreateInfo pci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    pci.initialDataSize = data.size();
    pci.pInitialData = data.empty() ? nullptr : data.data();
    if (vkCreatePipelineCache(device_, &pci, nullptr, &pipeline_cache_) != VK_SUCCESS) {
        pci.initialDataSize = 0, pci.pInitialData = nullptr; // a corrupt or rejected cache: start empty
        vkCreatePipelineCache(device_, &pci, nullptr, &pipeline_cache_);
    }
}

// The fixed binding table as descriptor-heap mappings, the same for every stage of every pipeline: sets 0 and 1 onto
// the resource and sampler heaps, set 2 bindings 0-4 onto the uniform blocks of design 5.12 (tables 0-2, the sampler
// heap, the builder's root table), each at the address the layer pushes at bytes 80 + 8k (root_binding.h TableBlocks),
// set 2 binding 5 onto the range table of design 5.13 at indirect offset +0 (range_table.h), set 2 bindings 7-9 onto
// the native bounded storage-buffer, uniform-texel-buffer, and storage-texel-buffer partitions of the resource heap
// (native_buffer_abi.h). Set 2 binding 6 is retired: shaders load a TLAS through its slot (rt_tlas_table.h).
// When `native_v1` is true (the override's `.desc` says `abi native-v1`), appends set 3 bindings 0..5
// (native_binding_abi.h): the SSBO, UBO, uniform-texel and storage-texel partitions as typed arrays, the bound
// resource heap's words as one SSBO named by push byte 176, and RtManager's TLAS slot buffer as one fixed SSBO.
// lift_abi_check.py checks descriptor coverage against these mappings.
namespace {
// Whether a stage maps set 3: its SPIR-V when present (any DescriptorSet 3 decoration: the native binding ABI's set),
// else what its sidecar recorded (a binary restore has no SPIR-V). A module that declares set 3 without its
// translation saying `abi native-v1` (or the reverse) would bind root views wrongly: stop.
bool spirv_declares_native_set(const std::vector<uint32_t>& spirv) noexcept {
    if (spirv.size() < 5 || spirv[0] != 0x07230203u)
        return false;
    for (size_t i = 5; i < spirv.size();) {
        const uint32_t wc = spirv[i] >> 16, op = spirv[i] & 0xffffu;
        if (!wc || wc > spirv.size() - i || op == 54u) // OpFunction: annotations are done
            break;
        if (op == 71u && wc == 4u && spirv[i + 2] == 34u && spirv[i + 3] == native_abi::kNativeSet)
            return true; // OpDecorate DescriptorSet 3
        i += wc;
    }
    return false;
}
bool spirv_uses_retired_bindings(const std::vector<uint32_t>& spirv) {
    std::vector<uint32_t> set2;
    std::vector<uint32_t> retired;
    for (size_t i = 5; i < spirv.size();) {
        const uint32_t wc = spirv[i] >> 16, op = spirv[i] & 0xffffu;
        if (!wc || wc > spirv.size() - i || op == 54u) // OpFunction
            break;
        if (op == 71u && wc == 4u) { // OpDecorate
            const uint32_t decoration = spirv[i + 2], value = spirv[i + 3];
            if (decoration == 34u && value == kNativeBufferSet) // DescriptorSet
                set2.push_back(spirv[i + 1]);
            if (decoration == 33u && value >= 10u) // Binding
                retired.push_back(spirv[i + 1]);
        }
        i += wc;
    }
    return std::any_of(retired.begin(), retired.end(),
                       [&](uint32_t id) { return std::ranges::find(set2, id) != set2.end(); });
}
bool stage_uses_retired_bindings(const HeapGraphicsPipeline::Stage& stage) {
    return stage.spirv && spirv_uses_retired_bindings(*stage.spirv);
}
bool stage_native_v1(const HeapGraphicsPipeline::Stage& s) {
    if (!s.spirv)
        return s.native_v1;
    // A stage declaring Set 3 bindings must opt into `abi native-v1`. A pure image-only / depth-only / passthrough
    // stage may also declare `abi native-v1` with zero Set 3 bindings so it links cleanly with native-v1 peer stages.
    if (spirv_declares_native_set(*s.spirv) && !s.native_v1)
        stop_loudly("a stage declaring set 3 without `abi native-v1` in its .desc", 0);
    return s.native_v1;
}
// A graphics pipeline is native-v1 as a whole or not at all (native_binding_abi.h): one root-argument form per bind
// point.
bool graphics_stages_native(const HeapGraphicsPipeline::Stage* stages, uint32_t count) {
    uint32_t native = 0;
    for (uint32_t i = 0; i < count; ++i)
        native += stage_native_v1(stages[i]) ? 1u : 0u;
    if (native && native != count)
        stop_loudly("a graphics pipeline mixing native-v1 and v1 stages (root views take one form per bind point)",
                    native);
    return native != 0;
}
} // namespace

VkPipeline VkDeviceContext::note_pipeline_native(VkPipeline pipe, bool native, bool shader_library) {
    if (!pipe || (!native && !shader_library && native_pipeline_count_.load(std::memory_order_acquire) == 0 &&
                  gpl_shader_library_count_.load(std::memory_order_acquire) == 0))
        return pipe;
    // Every pipeline the device makes passes here, so a handle the driver reuses gets its new value.
    std::unique_lock<std::shared_mutex> lk(native_pipelines_mu_);
    if (native)
        native_pipelines_.insert(pipe);
    else
        native_pipelines_.erase(pipe);
    if (shader_library)
        gpl_shader_library_native_[pipe] = native;
    else
        gpl_shader_library_native_.erase(pipe);
    native_pipeline_count_.store(uint32_t(native_pipelines_.size()), std::memory_order_release);
    gpl_shader_library_count_.store(uint32_t(gpl_shader_library_native_.size()), std::memory_order_release);
    return pipe;
}

bool VkDeviceContext::linked_libraries_native(const VkPipeline* libs, uint32_t count) const {
    // The pre-rasterization and fragment shader libraries that use descriptors must agree. A descriptor-free
    // depth-only quad sample mask shader, vertex input and fragment output libraries have no say.
    uint32_t native = 0, v1 = 0;
    {
        std::shared_lock<std::shared_mutex> lk(native_pipelines_mu_);
        for (uint32_t i = 0; i < count; ++i)
            if (auto it = gpl_shader_library_native_.find(libs[i]); it != gpl_shader_library_native_.end())
                ++(it->second ? native : v1);
    }
    if (native && v1)
        stop_loudly("GPL link of native-v1 and v1 shader libraries (root views take one form per bind point)", native);
    return native != 0;
}

static_assert(native_abi::kHeapWordsIdxPushOffset >= xlat::kHeapTracePushOffset + sizeof(uint64_t));
uint32_t VkDeviceContext::heap_mappings(VkDescriptorSetAndBindingMappingEXT (&maps)[kHeapMappingCountMax],
                                        bool native_v1) const {
    if (native_v1 && heaps_.max_push_data_size() < native_abi::kNativeAbiPushBytes)
        stop_loudly("heap_mappings: a native-v1 pipeline on a device with less push data than its heap-words index", 0);
    uint32_t count = kHeapMappingCount;
    const uint32_t total = kHeapMappingCount + (native_v1 ? native_abi::kSet3BindingCount : 0u);
    for (uint32_t i = 0; i < total; ++i)
        maps[i] = {};
    for (int i = 0; i < 2; ++i) {
        maps[i].sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT;
        maps[i].descriptorSet = uint32_t(i);
        maps[i].bindingCount = 1;
        maps[i].source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT;
    }
    for (uint32_t k = 0; k < 5; ++k) {
        VkDescriptorSetAndBindingMappingEXT& m = maps[2 + k];
        m.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT;
        m.descriptorSet = kTableBlockSet;
        m.firstBinding = k;
        m.bindingCount = 1;
        m.resourceMask = VK_SPIRV_RESOURCE_TYPE_UNIFORM_BUFFER_BIT_EXT;
        m.source = VK_DESCRIPTOR_MAPPING_SOURCE_PUSH_ADDRESS_EXT;
        m.sourceData.pushAddressOffset = kTableBlocksPushOffset + 8 * k;
    }
    VkDescriptorSetAndBindingMappingEXT& rt = maps[7];
    rt.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT;
    rt.descriptorSet = kTableBlockSet;
    rt.firstBinding = kRangeTableBinding;
    rt.bindingCount = 1;
    rt.resourceMask = VK_SPIRV_RESOURCE_TYPE_UNIFORM_BUFFER_BIT_EXT;
    rt.source = VK_DESCRIPTOR_MAPPING_SOURCE_INDIRECT_ADDRESS_EXT;
    rt.sourceData.indirectAddress.pushOffset = kRangeTablePushOffset;
    rt.sourceData.indirectAddress.addressOffset = 0;
    // Set 2 binding 7: native bounded storage buffers (read-only & read-write SSBOs).
    VkDescriptorSetAndBindingMappingEXT& ssbo = maps[8];
    ssbo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT;
    ssbo.descriptorSet = kNativeBufferSet;
    ssbo.firstBinding = kNativeStorageBufferBinding;
    ssbo.bindingCount = 1;
    ssbo.resourceMask = VK_SPIRV_RESOURCE_TYPE_READ_ONLY_STORAGE_BUFFER_BIT_EXT |
                        VK_SPIRV_RESOURCE_TYPE_READ_WRITE_STORAGE_BUFFER_BIT_EXT;
    ssbo.source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT;
    ssbo.sourceData.constantOffset.heapOffset = heaps_.storage_buffer_offset();
    ssbo.sourceData.constantOffset.heapArrayStride = heaps_.buffer_stride();
    // Set 2 binding 8: native bounded uniform texel buffers (OpTypeImage Dim=Buffer Sampled=1).
    VkDescriptorSetAndBindingMappingEXT& utex = maps[9];
    utex.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT;
    utex.descriptorSet = kNativeBufferSet;
    utex.firstBinding = kNativeUniformTexelBufferBinding;
    utex.bindingCount = 1;
    utex.resourceMask = VK_SPIRV_RESOURCE_TYPE_SAMPLED_IMAGE_BIT_EXT;
    utex.source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT;
    utex.sourceData.constantOffset.heapOffset = heaps_.uniform_texel_offset();
    utex.sourceData.constantOffset.heapArrayStride = heaps_.image_stride();
    // Set 2 binding 9: native bounded storage texel buffers (OpTypeImage Dim=Buffer Sampled=2).
    VkDescriptorSetAndBindingMappingEXT& stex = maps[10];
    stex.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT;
    stex.descriptorSet = kNativeBufferSet;
    stex.firstBinding = kNativeStorageTexelBufferBinding;
    stex.bindingCount = 1;
    stex.resourceMask =
        VK_SPIRV_RESOURCE_TYPE_READ_ONLY_IMAGE_BIT_EXT | VK_SPIRV_RESOURCE_TYPE_READ_WRITE_IMAGE_BIT_EXT;
    stex.source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT;
    stex.sourceData.constantOffset.heapOffset = heaps_.storage_texel_offset();
    stex.sourceData.constantOffset.heapArrayStride = heaps_.image_stride();
    maps[0].resourceMask = VK_SPIRV_RESOURCE_TYPE_SAMPLED_IMAGE_BIT_EXT |
                           VK_SPIRV_RESOURCE_TYPE_READ_ONLY_IMAGE_BIT_EXT |
                           VK_SPIRV_RESOURCE_TYPE_READ_WRITE_IMAGE_BIT_EXT;
    maps[0].sourceData.constantOffset.heapArrayStride = heaps_.image_stride();
    maps[1].resourceMask = VK_SPIRV_RESOURCE_TYPE_SAMPLER_BIT_EXT;
    maps[1].sourceData.constantOffset.heapArrayStride = heaps_.sampler_stride();
    maps[1].sourceData.constantOffset.samplerHeapArrayStride = heaps_.sampler_stride();
    if (native_v1) {
        constexpr VkSpirvResourceTypeFlagsEXT kSsbo = VK_SPIRV_RESOURCE_TYPE_READ_ONLY_STORAGE_BUFFER_BIT_EXT |
                                                      VK_SPIRV_RESOURCE_TYPE_READ_WRITE_STORAGE_BUFFER_BIT_EXT;
        auto set3 = [&](uint32_t binding, VkSpirvResourceTypeFlagsEXT mask) -> VkDescriptorSetAndBindingMappingEXT& {
            VkDescriptorSetAndBindingMappingEXT& m = maps[count++];
            m.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT;
            m.descriptorSet = native_abi::kNativeSet;
            m.firstBinding = binding;
            m.bindingCount = 1;
            m.resourceMask = mask;
            m.source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT;
            return m;
        };
        VkDescriptorSetAndBindingMappingEXT& ssbo3 = set3(native_abi::kSet3SsboBinding, kSsbo);
        ssbo3.sourceData.constantOffset.heapOffset = heaps_.storage_buffer_offset();
        ssbo3.sourceData.constantOffset.heapArrayStride = heaps_.buffer_stride();
        VkDescriptorSetAndBindingMappingEXT& ubo3 =
            set3(native_abi::kSet3UboBinding, VK_SPIRV_RESOURCE_TYPE_UNIFORM_BUFFER_BIT_EXT);
        ubo3.sourceData.constantOffset.heapOffset = heaps_.uniform_buffer_offset();
        ubo3.sourceData.constantOffset.heapArrayStride = heaps_.buffer_stride();
        VkDescriptorSetAndBindingMappingEXT& utex3 =
            set3(native_abi::kSet3UniformTexelBinding, VK_SPIRV_RESOURCE_TYPE_SAMPLED_IMAGE_BIT_EXT);
        utex3.sourceData.constantOffset.heapOffset = heaps_.uniform_texel_offset();
        utex3.sourceData.constantOffset.heapArrayStride = heaps_.image_stride();
        VkDescriptorSetAndBindingMappingEXT& stex3 =
            set3(native_abi::kSet3StorageTexelBinding,
                 VK_SPIRV_RESOURCE_TYPE_READ_ONLY_IMAGE_BIT_EXT | VK_SPIRV_RESOURCE_TYPE_READ_WRITE_IMAGE_BIT_EXT);
        stex3.sourceData.constantOffset.heapOffset = heaps_.storage_texel_offset();
        stex3.sourceData.constantOffset.heapArrayStride = heaps_.image_stride();
        // 3/4: one SSBO over the bound CBV/SRV/UAV heap's slots, its SSBO index pushed at byte 176 (0: the null SSBO).
        VkDescriptorSetAndBindingMappingEXT& words3 = set3(native_abi::kSet3HeapWordsBinding, kSsbo);
        words3.source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_PUSH_INDEX_EXT;
        words3.sourceData.pushIndex.heapOffset = heaps_.storage_buffer_offset();
        words3.sourceData.pushIndex.pushOffset = native_abi::kHeapWordsIdxPushOffset;
        words3.sourceData.pushIndex.heapIndexStride = heaps_.buffer_stride();
        words3.sourceData.pushIndex.heapArrayStride = heaps_.buffer_stride();
        // 3/5: the fixed SSBO descriptor over RtManager's TLAS slot buffer (the null SSBO until RT is up).
        VkDescriptorSetAndBindingMappingEXT& tlas3 = set3(native_abi::kSet3TlasSlotsBinding, kSsbo);
        tlas3.sourceData.constantOffset.heapOffset =
            heaps_.storage_buffer_offset() + heaps_.tlas_slots_ssbo_index() * heaps_.buffer_stride();
        tlas3.sourceData.constantOffset.heapArrayStride = heaps_.buffer_stride();
    }
    if (guard_slot_) {
        auto& m = maps[count++];
        m = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT};
        m.descriptorSet = DescriptorGuard::kSet;
        m.bindingCount = 1;
        m.resourceMask = VK_SPIRV_RESOURCE_TYPE_READ_WRITE_STORAGE_BUFFER_BIT_EXT;
        m.source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT;
        m.sourceData.constantOffset.heapOffset = heaps_.storage_buffer_offset() + guard_slot_ * heaps_.buffer_stride();
        m.sourceData.constantOffset.heapArrayStride = heaps_.buffer_stride();
    }
    return count;
}

bool VkDeviceContext::extract_and_release_binaries(VkPipeline pipe, std::vector<PipelineBinaryBlob>& out) {
    const prepare_stats::Scope timed(prepare_stats::Bucket::binary_extract);
    out.clear();
    if (!caps_.pipeline_binary || !pipe)
        return false;
    auto release_captured = [&] {
        VkReleaseCapturedPipelineDataInfoKHR rel{VK_STRUCTURE_TYPE_RELEASE_CAPTURED_PIPELINE_DATA_INFO_KHR};
        rel.pipeline = pipe;
        procs_.release_captured_pipeline_data(device_, &rel, nullptr);
    };
    VkPipelineBinaryCreateInfoKHR bci{VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR};
    bci.pipeline = pipe;
    VkPipelineBinaryHandlesInfoKHR hi{VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR};
    if (procs_.create_pipeline_binaries(device_, &bci, nullptr, &hi) != VK_SUCCESS || hi.pipelineBinaryCount == 0) {
        release_captured();
        return false;
    }
    std::vector<VkPipelineBinaryKHR> handles(hi.pipelineBinaryCount, VK_NULL_HANDLE);
    hi.pPipelineBinaries = handles.data();
    bool ok = procs_.create_pipeline_binaries(device_, &bci, nullptr, &hi) == VK_SUCCESS;
    if (ok) {
        out.resize(handles.size());
        for (size_t i = 0; i < handles.size(); ++i) {
            VkPipelineBinaryDataInfoKHR di{VK_STRUCTURE_TYPE_PIPELINE_BINARY_DATA_INFO_KHR};
            di.pipelineBinary = handles[i];
            VkPipelineBinaryKeyKHR key{VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
            size_t sz = 0;
            if (procs_.get_pipeline_binary_data(device_, &di, &key, &sz, nullptr) != VK_SUCCESS || sz == 0 ||
                key.keySize == 0 || key.keySize > sizeof(out[i].key)) {
                ok = false;
                break;
            }
            out[i].key_size = key.keySize;
            std::memcpy(out[i].key, key.key, key.keySize);
            out[i].data.resize(sz);
            if (procs_.get_pipeline_binary_data(device_, &di, &key, &sz, out[i].data.data()) != VK_SUCCESS) {
                ok = false;
                break;
            }
            out[i].data.resize(sz);
        }
    }
    destroy_binary_handles(handles);
    release_captured();
    if (!ok) {
        out.clear();
        return false;
    }
    // Stopgap workaround for NVIDIA 620.73.04 VK_KHR_pipeline_binary fault: vkCreate*Pipelines ignores the
    // _NVDICT_ handle on restore and returns VK_PIPELINE_COMPILE_REQUIRED; replace once a driver restores its own
    // dictionary-compressed binaries.
    if (phys_props_.vendorID == kNvidiaVendorId)
        return transcode_nvidia_nvdict_blobs_impl(nvdict_, out);
    return true;
}

bool VkDeviceContext::create_binary_handles(const std::vector<PipelineBinaryBlob>& blobs,
                                            std::vector<VkPipelineBinaryKHR>& out, std::string& why) {
    const prepare_stats::Scope timed(prepare_stats::Bucket::binary_handles);
    out.clear();
    if (!caps_.pipeline_binary || blobs.empty()) {
        why = !caps_.pipeline_binary ? "device lacks VK_KHR_pipeline_binary" : "empty binary list";
        return false;
    }
    std::vector<VkPipelineBinaryKeyKHR> keys(blobs.size());
    std::vector<VkPipelineBinaryDataKHR> datas(blobs.size());
    for (size_t i = 0; i < blobs.size(); ++i) {
        keys[i] = {VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR, nullptr, blobs[i].key_size, {}};
        std::memcpy(keys[i].key, blobs[i].key, blobs[i].key_size);
        datas[i].dataSize = blobs[i].data.size();
        datas[i].pData = const_cast<uint8_t*>(blobs[i].data.data());
    }
    VkPipelineBinaryKeysAndDataKHR kd{uint32_t(keys.size()), keys.data(), datas.data()};
    VkPipelineBinaryCreateInfoKHR bci{VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR};
    bci.pKeysAndDataInfo = &kd;
    out.assign(blobs.size(), VK_NULL_HANDLE);
    VkPipelineBinaryHandlesInfoKHR hi{VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR};
    hi.pipelineBinaryCount = uint32_t(out.size());
    hi.pPipelineBinaries = out.data();
    const VkResult r = procs_.create_pipeline_binaries(device_, &bci, nullptr, &hi);
    if (r != VK_SUCCESS) {
        why = "vkCreatePipelineBinariesKHR failed (" + std::to_string(int(r)) + ")";
        destroy_binary_handles(out);
        out.clear();
        return false;
    }
    return true;
}

void VkDeviceContext::destroy_binary_handles(const std::vector<VkPipelineBinaryKHR>& handles) {
    if (!procs_.destroy_pipeline_binary)
        return;
    for (VkPipelineBinaryKHR h : handles)
        if (h)
            procs_.destroy_pipeline_binary(device_, h, nullptr);
}

namespace {

// Returns true if the SPIR-V module contains any sampled-image texel read (which reads T# word 0, the depth image
// for a depth-storage UAV, rather than word 7, the storage colour twin). Storage ops (OpImageRead=98 / OpImageWrite=99
// / OpImageSparseRead=320) read word 7 and return false.
bool spirv_uses_sampled_image_read(const std::vector<uint32_t>& spirv) noexcept {
    if (spirv.size() < 5u || spirv[0] != 0x07230203u)
        return true;
    size_t i = 5u;
    while (i < spirv.size()) {
        const uint32_t hdr = spirv[i];
        const uint32_t wc = hdr >> 16u;
        const uint32_t op = hdr & 0xFFFFu;
        if (wc == 0u || i + wc > spirv.size())
            return true;
        if ((op >= 87u && op <= 97u) || (op >= 305u && op <= 315u))
            return true;
        i += wc;
    }
    return false;
}

} // namespace

bool VkDeviceContext::create_guarded_module(const std::vector<uint32_t>& code, VkShaderModule& module,
                                            std::string& why) {
    std::vector<uint32_t> replacement;
    if (guard_slot_) {
        DescriptorGuard guard{{heaps_.image_capacity(), heaps_.sampler_capacity(), heaps_.storage_buffer_capacity(),
                               heaps_.uniform_texel_capacity(), heaps_.storage_texel_capacity(), heaps_.uniform_buffer_capacity()},
                              config_.diag.descriptor_guard, config_.diag.heap_watch};
        if (!instrument_descriptors(code, guard, replacement, why))
            return false;
    }
    const auto& words = replacement.empty() ? code : replacement;
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = words.size() * sizeof(uint32_t);
    smi.pCode = words.data();
    if (words.empty() || vkCreateShaderModule(device_, &smi, nullptr, &module) != VK_SUCCESS) {
        why = "vkCreateShaderModule failed";
        return false;
    }
    return true;
}

VkPipeline VkDeviceContext::create_heap_compute_pipeline(const ProgramTranslation& t, std::string& why,
                                                         VkPipelineCache cache, std::string_view name, bool* in_cache,
                                                         std::vector<PipelineBinaryBlob>* capture_out) {
    if (spirv_uses_retired_bindings(t.spirv)) {
        why = "compute shader uses retired descriptor bindings";
        return VK_NULL_HANDLE;
    }
    VkShaderModule mod = VK_NULL_HANDLE;
    if (!create_guarded_module(t.spirv, mod, why))
        return VK_NULL_HANDLE;
    if (debug_labels_.on() && !name.empty()) {
        debug_labels_.name(device_, VK_OBJECT_TYPE_SHADER_MODULE, reinterpret_cast<uint64_t>(mod), "%.*s",
                           int(name.size()), name.data());
    }
    VkDescriptorSetAndBindingMappingEXT maps[kHeapMappingCountMax];
    VkShaderDescriptorSetAndBindingMappingInfoEXT mi{
        VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT};
    if (spirv_declares_native_set(t.spirv) && !t.native_abi)
        stop_loudly("a compute program declaring set 3 without `abi native-v1` in its .desc", 0);
    mi.mappingCount = heap_mappings(maps, t.native_abi);
    mi.pMappings = maps;
    std::vector<VkSpecializationMapEntry> entries;
    std::vector<uint32_t> values;
    for (auto [id, v] : t.specialisation) {
        entries.push_back({id, uint32_t(values.size() * 4), 4});
        values.push_back(v);
    }
    VkSpecializationInfo spec{uint32_t(entries.size()), entries.data(), values.size() * 4, values.data()};
    const bool capture = capture_out != nullptr && caps_.pipeline_binary;
    VkPipelineCreateFlags2CreateInfo f2{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO};
    f2.flags =
        VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT | (capture ? VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR : 0ull);
    const uint64_t stats_hash = std::exchange(g_pipeline_stats_hash, 0); // DIAGNOSTIC (perf-frametime)
    if (stats_hash && caps_.pipeline_exec_stats)
        f2.flags |= VK_PIPELINE_CREATE_2_CAPTURE_STATISTICS_BIT_KHR;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, &f2};
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.pNext = &mi;
    ci.stage.flags = t.full_subgroups ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = mod;
    ci.stage.pName = "main";
    ci.stage.pSpecializationInfo = entries.empty() ? nullptr : &spec;
    // The card's limits for what the translation states (translation_provider.h).
    VkPhysicalDeviceVulkan13Properties p13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &p13};
    vkGetPhysicalDeviceProperties2(phys_, &p2);
    why = compute_limits_refusal(t, p2.properties.limits.maxComputeSharedMemorySize, p13.minSubgroupSize,
                                 p13.maxSubgroupSize);
    if (why.empty() && t.needs_uniform_control_flow && !caps_.uniform_control_flow)
        why = "the translation needs VK_KHR_shader_subgroup_uniform_control_flow, which this device lacks";
    if (why.empty() && t.needs_image_int64_atomics && !caps_.image_int64_atomics)
        why = "the translation needs 64-bit image atomics (shaderImageInt64Atomics), which this device lacks";
    if (!why.empty()) {
        vkDestroyShaderModule(device_, mod, nullptr);
        return VK_NULL_HANDLE;
    }
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    rss.requiredSubgroupSize = t.required_subgroup_size;
    if (t.required_subgroup_size) {
        rss.pNext = ci.stage.pNext;
        ci.stage.pNext = &rss;
    }
    // VUID-vkCreateComputePipelines-pNext-09617: CAPTURE_DATA_BIT_KHR requires pipelineCache == VK_NULL_HANDLE.
    const VkPipelineCache use_cache = capture ? VK_NULL_HANDLE : cache;
    VkPipeline pipe = VK_NULL_HANDLE;
    const bool reads_sampled = spirv_uses_sampled_image_read(t.spirv);
    auto record_sampled_read = [&](VkPipeline p) {
        if (!p)
            return;
        std::unique_lock<std::shared_mutex> lk(compute_sampled_read_mu_);
        if (reads_sampled)
            compute_no_sampled_read_pipes_.erase(p);
        else
            compute_no_sampled_read_pipes_.insert(p);
    };
    // A large module takes the compile lock only when the driver must compile it: a cache hit (the game's start after
    // a prebuild) never waits behind another engineer's compile (the game's own watchdog ends it at 30 s).
    if (!capture && (in_cache || t.spirv.size() >= memory::HeavyCompileLock::words)) {
        f2.flags |= VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
        const VkResult r = prepare_stats::timed(prepare_stats::Bucket::driver_create, [&] { return vkCreateComputePipelines(device_, use_cache, 1, &ci, nullptr, &pipe); });
        f2.flags &= ~VkPipelineCreateFlags2(VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT);
        if (in_cache)
            *in_cache = r == VK_SUCCESS;
        if (r == VK_SUCCESS) {
            vkDestroyShaderModule(device_, mod, nullptr);
            if (stats_hash && caps_.pipeline_exec_stats)
                dump_pipeline_exec_stats(device_, pipe, stats_hash); // DIAGNOSTIC (perf-frametime)
            record_sampled_read(pipe);
            return note_pipeline_native(pipe, t.native_abi);
        }
        pipe = VK_NULL_HANDLE;
    } else if (in_cache) {
        *in_cache = false;
    }
    memory::HeavyCompileLock compile_lock({t.spirv.size()}, name, memory::heavy_compile_ticket);
    if (prepare_stats::timed(prepare_stats::Bucket::driver_create, [&] { return vkCreateComputePipelines(device_, use_cache, 1, &ci, nullptr, &pipe); }) != VK_SUCCESS) {
        why = "vkCreateComputePipelines failed";
        pipe = VK_NULL_HANDLE;
    }
    compile_lock.release();
    vkDestroyShaderModule(device_, mod, nullptr);
    if (pipe && stats_hash && caps_.pipeline_exec_stats)
        dump_pipeline_exec_stats(device_, pipe, stats_hash); // DIAGNOSTIC (perf-frametime)
    if (pipe && capture)
        extract_and_release_binaries(pipe, *capture_out);
    record_sampled_read(pipe);
    return note_pipeline_native(pipe, t.native_abi);
}

VkPipeline VkDeviceContext::restore_heap_compute_pipeline(const ComputeBinaryRestoreDesc& d,
                                                          const std::vector<PipelineBinaryBlob>& blobs,
                                                          std::string& why) {
    std::vector<VkPipelineBinaryKHR> handles;
    if (!create_binary_handles(blobs, handles, why))
        return VK_NULL_HANDLE;
    VkDescriptorSetAndBindingMappingEXT maps[kHeapMappingCountMax];
    VkShaderDescriptorSetAndBindingMappingInfoEXT mi{
        VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT};
    mi.mappingCount = heap_mappings(maps, d.native_v1);
    mi.pMappings = maps;
    std::vector<VkSpecializationMapEntry> entries;
    std::vector<uint32_t> values;
    if (d.specialisation)
        for (auto [id, v] : *d.specialisation) {
            entries.push_back({id, uint32_t(values.size() * 4), 4});
            values.push_back(v);
        }
    VkSpecializationInfo spec{uint32_t(entries.size()), entries.data(), values.size() * 4, values.data()};
    VkPipelineBinaryInfoKHR pbi{VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR};
    pbi.binaryCount = uint32_t(handles.size());
    pbi.pPipelineBinaries = handles.data();
    VkPipelineCreateFlags2CreateInfo f2{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO, &pbi};
    f2.flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, &f2};
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.pNext = &mi;
    ci.stage.flags = d.full_subgroups ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = VK_NULL_HANDLE;
    ci.stage.pName = "main";
    ci.stage.pSpecializationInfo = entries.empty() ? nullptr : &spec;
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    rss.requiredSubgroupSize = d.required_subgroup_size;
    if (d.required_subgroup_size) {
        rss.pNext = ci.stage.pNext;
        ci.stage.pNext = &rss;
    }
    VkPipeline pipe = VK_NULL_HANDLE;
    const VkResult r = prepare_stats::timed(prepare_stats::Bucket::driver_restore, [&] { return vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &ci, nullptr, &pipe); });
    destroy_binary_handles(handles);
    if (r != VK_SUCCESS) {
        why = "vkCreateComputePipelines (binary restore) failed (" + std::to_string(int(r)) + ")";
        return VK_NULL_HANDLE;
    }
    {
        // Binary restore has no SPIR-V body: conservatively clear any recycled handle so `may_read_sampled` is true.
        std::unique_lock<std::shared_mutex> lk(compute_sampled_read_mu_);
        compute_no_sampled_read_pipes_.erase(pipe);
    }
    return note_pipeline_native(pipe, d.native_v1);
}

VkPipeline VkDeviceContext::create_or_restore_heap_graphics_pipeline(
    const HeapGraphicsPipeline& p, const std::vector<PipelineBinaryBlob>* restore_blobs, std::string& why,
    VkPipelineCache cache, bool* in_cache, std::string_view name, std::vector<PipelineBinaryBlob>* capture_out) {
    if (!p.desc || p.stage_count > 6u) {
        why = "invalid graphics pipeline description";
        return VK_NULL_HANDLE;
    }
    if (std::any_of(p.stages, p.stages + p.stage_count, stage_uses_retired_bindings)) {
        why = "graphics shader uses retired descriptor bindings";
        return VK_NULL_HANDLE;
    }
    // Before any Vulkan call: every stage agrees with its SPIR-V and with the others (native_binding_abi.h).
    const bool pipe_native = graphics_stages_native(p.stages, p.stage_count);
    if (device_ == VK_NULL_HANDLE) {
        why = "no Vulkan device";
        return VK_NULL_HANDLE;
    }
    const GraphicsPipelineDesc& d = *p.desc;
    // The console's conservative rasterisation (mode 1, ON): overestimation, as D3D12's tier 1 and up. Was dropped
    // without a word before 2026-11-24; a card without the extension refuses the pipeline.
    if (d.d3d_rasterizer.conservative_raster == 1u && !caps_.conservative_raster) {
        why = "conservative rasterisation, and " + gpu_name_ + " lacks VK_EXT_conservative_rasterization";
        return VK_NULL_HANDLE;
    }
    std::vector<VkPipelineBinaryKHR> handles;
    if (restore_blobs && !create_binary_handles(*restore_blobs, handles, why))
        return VK_NULL_HANDLE;
    struct StageMappingSlot {
        uint8_t key = 0;
        VkDescriptorSetAndBindingMappingEXT maps[kHeapMappingCountMax];
        VkShaderDescriptorSetAndBindingMappingInfoEXT info{
            VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT};
    };
    StageMappingSlot stage_maps[6];
    uint32_t stage_map_count = 0;
    auto mapping_for_stage =
        [&](const HeapGraphicsPipeline::Stage& s) -> VkShaderDescriptorSetAndBindingMappingInfoEXT* {
        const bool native = stage_native_v1(s);
        const bool key = native;
        for (uint32_t i = 0; i < stage_map_count; ++i)
            if (stage_maps[i].key == key)
                return &stage_maps[i].info;
        StageMappingSlot& slot = stage_maps[stage_map_count++];
        slot.key = key;
        slot.info.mappingCount = heap_mappings(slot.maps, native);
        slot.info.pMappings = slot.maps;
        return &slot.info;
    };
    VkShaderModule mods[6] = {};
    VkPipelineShaderStageCreateInfo st[6]{};
    VkSpecializationInfo spec[6]{};
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss[6]{};
    std::vector<VkSpecializationMapEntry> entries[6];
    std::vector<uint32_t> values[6];
    auto destroy = [&] {
        for (VkShaderModule m : mods)
            if (m)
                vkDestroyShaderModule(device_, m, nullptr);
        if (!handles.empty())
            destroy_binary_handles(handles);
    };
    size_t largest = 0;
    for (uint32_t i = 0; i < p.stage_count; ++i) {
        const HeapGraphicsPipeline::Stage& s = p.stages[i];
        if (!restore_blobs) {
            if (!s.spirv || s.spirv->empty()) {
                why = "vkCreateShaderModule failed";
                destroy();
                return VK_NULL_HANDLE;
            }
            largest = std::max(largest, s.spirv->size());
            if (!create_guarded_module(*s.spirv, mods[i], why)) {
                destroy();
                return VK_NULL_HANDLE;
            }
        }
        if (s.specialisation)
            for (auto [id, v] : *s.specialisation) {
                entries[i].push_back({id, uint32_t(values[i].size() * 4), 4});
                values[i].push_back(v);
            }
        spec[i] = {uint32_t(entries[i].size()), entries[i].data(), values[i].size() * 4, values[i].data()};
        VkShaderDescriptorSetAndBindingMappingInfoEXT* stage_mi = mapping_for_stage(s);
        st[i].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        st[i].pNext = stage_mi;
        st[i].stage = s.stage;
        st[i].module = mods[i];
        st[i].pName = "main";
        st[i].pSpecializationInfo = entries[i].empty() ? nullptr : &spec[i];
        st[i].flags = s.full_subgroups ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0;
        if (s.required_subgroup_size) {
            rss[i] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, stage_mi,
                      s.required_subgroup_size};
            st[i].pNext = &rss[i];
        }
    }
    VkPipelineVertexInputStateCreateInfo vin{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vin.vertexBindingDescriptionCount = uint32_t(p.bindings.size());
    vin.pVertexBindingDescriptions = p.bindings.data();
    vin.vertexAttributeDescriptionCount = uint32_t(p.attributes.size());
    vin.pVertexAttributeDescriptions = p.attributes.data();
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = p.topology;
    VkPipelineTessellationStateCreateInfo ts{VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO};
    ts.patchControlPoints = p.patch_control_points;
    VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO}; // counts dynamic
    // The description's fixed state, its pointers re-aimed at this copy. Depth bias and cull/front/depth-stencil
    // values are promoted to Vulkan 1.3 dynamic state and set in Translator::apply_pso_dynamic_state().
    VkPipelineRasterizationStateCreateInfo rs = d.vk_raster_state;
    rs.pNext = nullptr;
    VkPipelineRasterizationDepthClipStateCreateInfoEXT depth_clip{
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT};
    if (caps_.depth_clip_enable_ext) {
        const bool d3d_clip = (d.d3d_rasterizer.depth_clip_enable != 0);
        rs.depthClampEnable = VK_TRUE; // D3D12 always clamps depth to [MinDepth, MaxDepth]
        depth_clip.depthClipEnable = d3d_clip ? VK_TRUE : VK_FALSE;
        depth_clip.pNext = rs.pNext;
        rs.pNext = &depth_clip;
    }
    VkPipelineRasterizationConservativeStateCreateInfoEXT cons{
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT};
    if (d.d3d_rasterizer.conservative_raster == 1u) {
        cons.conservativeRasterizationMode = VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT;
        cons.pNext = rs.pNext;
        rs.pNext = &cons;
    }
    VkSampleMask sample_mask = p.quad_sample_mask ? 0xFFFFFFFFu : d.vk_sample_mask;
    VkPipelineMultisampleStateCreateInfo ms = d.vk_multisample_state;
    ms.pNext = nullptr;
    ms.pSampleMask = &sample_mask;
    VkPipelineDepthStencilStateCreateInfo ds = d.vk_depth_stencil_state;
    ds.pNext = nullptr;
    VkPipelineColorBlendAttachmentState blend_att[8];
    const uint32_t color_count = std::min<uint32_t>(d.vk_color_format_count, 8u);
    VkFormat color_formats[8];
    for (uint32_t i = 0; i < color_count; ++i) {
        color_formats[i] = render_format(d.vk_color_formats[i]); // as its render targets are held
        blend_att[i] = d.vk_blend_attachments[i];
        if (blend_att[i].blendEnable && !format_supports_blend(color_formats[i]))
            blend_att[i].blendEnable = VK_FALSE;
    }
    VkPipelineColorBlendStateCreateInfo cb = d.vk_blend_state;
    cb.pNext = nullptr;
    cb.attachmentCount = color_count;
    cb.pAttachments = blend_att;
    // The description's dynamic set, less the vertex stride when nothing is fetched (validation then wants a
    // vertex-buffer bind no draw needs). A draw rebinds vertex buffers whenever the pipeline's bindings change.
    VkDynamicState dyn_states[GraphicsPipelineDesc::kDynamicStateCount + 8];
    uint32_t dyn_count = 0;
    // A mesh pipeline has no input assembly: neither the topology nor a stride is its state.
    for (VkDynamicState s : d.vk_dynamic_states)
        if ((s != VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE || !p.bindings.empty()) &&
            (s != VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY || !p.mesh))
            dyn_states[dyn_count++] = s;
    if (vrs()) // RSSetShadingRate, per draw (Translator::apply_shading_rate)
        dyn_states[dyn_count++] = VK_DYNAMIC_STATE_FRAGMENT_SHADING_RATE_KHR;
    if (caps_.eds3_fo_dynamic) {
        dyn_states[dyn_count++] = VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT;
        dyn_states[dyn_count++] = VK_DYNAMIC_STATE_LOGIC_OP_ENABLE_EXT;
        dyn_states[dyn_count++] = VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT;
        dyn_states[dyn_count++] = VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT;
        dyn_states[dyn_count++] = VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT;
        if (caps_.eds2_logic_op)
            dyn_states[dyn_count++] = VK_DYNAMIC_STATE_LOGIC_OP_EXT;
        if (caps_.eds3_sample_mask)
            dyn_states[dyn_count++] = VK_DYNAMIC_STATE_SAMPLE_MASK_EXT;
    }
    VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dyn.dynamicStateCount = dyn_count;
    dyn.pDynamicStates = dyn_states;
    VkPipelineBinaryInfoKHR pbi{VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR};
    pbi.binaryCount = uint32_t(handles.size());
    pbi.pPipelineBinaries = handles.data();
    VkPipelineRenderingCreateInfo ri = d.vk_rendering_info;
    ri.pNext = restore_blobs ? static_cast<void*>(&pbi) : nullptr;
    ri.depthAttachmentFormat = device_format(ri.depthAttachmentFormat);
    ri.stencilAttachmentFormat = device_format(ri.stencilAttachmentFormat);
    ri.colorAttachmentCount = color_count;
    ri.pColorAttachmentFormats = color_formats;
    const bool capture = !restore_blobs && capture_out != nullptr && caps_.pipeline_binary;
    VkPipelineCreateFlags2CreateInfo f2{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO, &ri};
    f2.flags =
        VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT | (capture ? VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR : 0ull);
    VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &f2};
    gi.stageCount = p.stage_count;
    gi.pStages = st;
    gi.pVertexInputState = p.mesh ? nullptr : &vin;
    gi.pInputAssemblyState = p.mesh ? nullptr : &ia;
    gi.pTessellationState = p.patch_control_points ? &ts : nullptr;
    gi.pViewportState = &vps;
    gi.pRasterizationState = &rs;
    gi.pMultisampleState = &ms;
    gi.pDepthStencilState = &ds;
    gi.pColorBlendState = &cb;
    gi.pDynamicState = &dyn;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (restore_blobs) {
        const VkResult r = prepare_stats::timed(prepare_stats::Bucket::driver_restore, [&] { return vkCreateGraphicsPipelines(device_, VK_NULL_HANDLE, 1, &gi, nullptr, &pipe); });
        destroy();
        if (r != VK_SUCCESS) {
            why = "vkCreateGraphicsPipelines (binary restore) failed (" + std::to_string(int(r)) + ")";
            return VK_NULL_HANDLE;
        }
        return note_pipeline_native(pipe, pipe_native);
    }
    const VkPipelineCache use_cache = capture ? VK_NULL_HANDLE : cache;
    // Whether the driver's cache has it (--time-pipelines asks), and for a large module before taking the compile
    // lock: a cache hit never waits behind another engineer's compile.
    if (!capture && (in_cache || largest >= memory::HeavyCompileLock::words)) {
        f2.flags |= VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
        const VkResult r = prepare_stats::timed(prepare_stats::Bucket::driver_create, [&] { return vkCreateGraphicsPipelines(device_, use_cache, 1, &gi, nullptr, &pipe); });
        f2.flags &= ~VkPipelineCreateFlags2(VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT);
        if (in_cache)
            *in_cache = r == VK_SUCCESS;
        if (r == VK_SUCCESS) {
            destroy();
            return note_pipeline_native(pipe, pipe_native);
        }
        pipe = VK_NULL_HANDLE;
    } else if (in_cache) {
        *in_cache = false;
    }
    memory::HeavyCompileLock compile_lock(largest, name, memory::heavy_compile_ticket);
    if (VkResult r = prepare_stats::timed(prepare_stats::Bucket::driver_create, [&] { return vkCreateGraphicsPipelines(device_, use_cache, 1, &gi, nullptr, &pipe); }); r != VK_SUCCESS) {
        why = "vkCreateGraphicsPipelines failed (" + std::to_string(int(r)) + ")";
        pipe = VK_NULL_HANDLE;
    }
    compile_lock.release();
    destroy();
    if (pipe && capture)
        extract_and_release_binaries(pipe, *capture_out);
    return note_pipeline_native(pipe, pipe_native);
}

// gate 67c (GFX_CENSUS_GFX): a graphics pipeline with a listed stage program gets an instrumented census twin,
// registered for Translator::census_bind_gfx (pass 53's draws in GPU census frames)
void VkDeviceContext::census_gfx_twin(const HeapGraphicsPipeline& p, VkPipeline pipe, std::string_view name) {
    if (!pipe || !census::enabled() || !p.desc || name.find("[census]") != std::string_view::npos)
        return;
    if (!census::gfx_wants(p.desc->ms.hash_fnv1a) && !census::gfx_wants(p.desc->vs.hash_fnv1a) &&
        !census::gfx_wants(p.desc->ps.hash_fnv1a))
        return;
    HeapGraphicsPipeline cp = p;
    std::vector<uint32_t> mods[6];
    std::string why;
    bool ok = heaps_.max_push_data_size() >= xlat::CensusLayout::kPushOffset + sizeof(uint64_t);
    for (uint32_t i = 0; ok && i < p.stage_count; ++i) {
        if (!p.stages[i].spirv) {
            ok = false;
            why = "no SPIR-V";
            break;
        }
        mods[i] = *p.stages[i].spirv;
        ok = xlat::instrument_census(mods[i], why);
        cp.stages[i].spirv = &mods[i];
    }
    VkPipeline c = VK_NULL_HANDLE;
    if (ok) {
        std::string cname = std::string(name) + " [census]";
        c = create_or_restore_heap_graphics_pipeline(cp, nullptr, why, VK_NULL_HANDLE, nullptr, cname, nullptr);
    }
    if (c)
        census::gfx_register(reinterpret_cast<uint64_t>(pipe), reinterpret_cast<uint64_t>(c));
    std::fprintf(stderr, "[gfx] census graphics variant MS %016llx VS %016llx PS %016llx: %s%s\n",
                 static_cast<unsigned long long>(p.desc->ms.hash_fnv1a),
                 static_cast<unsigned long long>(p.desc->vs.hash_fnv1a),
                 static_cast<unsigned long long>(p.desc->ps.hash_fnv1a), c ? "built" : "not built: ", c ? "" : why.c_str());
}

VkPipeline VkDeviceContext::create_heap_graphics_pipeline(const HeapGraphicsPipeline& p, std::string& why,
                                                          VkPipelineCache cache, bool* in_cache, std::string_view name,
                                                          std::vector<PipelineBinaryBlob>* capture_out) {
    const VkPipeline pipe = create_or_restore_heap_graphics_pipeline(p, nullptr, why, cache, in_cache, name, capture_out);
    if (__builtin_expect(census::enabled(), 0))
        census_gfx_twin(p, pipe, name);
    return pipe;
}

VkPipeline VkDeviceContext::restore_heap_graphics_pipeline(const HeapGraphicsPipeline& p,
                                                           const std::vector<PipelineBinaryBlob>& blobs,
                                                           std::string& why) {
    const VkPipeline pipe = create_or_restore_heap_graphics_pipeline(p, &blobs, why, VK_NULL_HANDLE, nullptr, {}, nullptr);
    if (__builtin_expect(census::enabled(), 0))
        census_gfx_twin(p, pipe, {});
    return pipe;
}

VkPipeline VkDeviceContext::create_gpl_vertex_input(const GplVertexInputDesc& d, std::string& why) {
    VkPipelineVertexInputStateCreateInfo vin{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vin.vertexBindingDescriptionCount = uint32_t(d.bindings.size());
    vin.pVertexBindingDescriptions = d.bindings.data();
    vin.vertexAttributeDescriptionCount = uint32_t(d.attributes.size());
    vin.pVertexAttributeDescriptions = d.attributes.data();
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = d.topology;
    VkDynamicState dyns[2] = {VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY, VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE};
    VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dyn.dynamicStateCount = d.bindings.empty() ? 1u : 2u;
    dyn.pDynamicStates = dyns;
    VkGraphicsPipelineLibraryCreateInfoEXT gpl{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT};
    gpl.flags = VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT;
    VkPipelineCreateFlags2CreateInfo f2{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO, &gpl};
    f2.flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT | VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR;
    VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &f2};
    gi.pVertexInputState = &vin;
    gi.pInputAssemblyState = &ia;
    gi.pDynamicState = &dyn;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (VkResult r = prepare_stats::timed(prepare_stats::Bucket::driver_other, [&] { return vkCreateGraphicsPipelines(device_, VK_NULL_HANDLE, 1, &gi, nullptr, &pipe); }); r != VK_SUCCESS) {
        why = "vkCreateGraphicsPipelines (GPL VI) failed (" + std::to_string(int(r)) + ")";
        return VK_NULL_HANDLE;
    }
    return note_pipeline_native(pipe, false);
}

VkPipeline VkDeviceContext::create_gpl_pre_raster_impl(const GplPreRasterDesc& d, std::string& why, VkPipelineCache cache,
                                                  bool* in_cache, std::string_view name,
                                                  std::vector<PipelineBinaryBlob>* capture_out) {
    if (d.conservative_raster == 1u && !caps_.conservative_raster) {
        why = "conservative rasterisation, and " + gpu_name_ + " lacks VK_EXT_conservative_rasterization";
        return VK_NULL_HANDLE;
    }
    if (std::any_of(d.stages, d.stages + d.stage_count, stage_uses_retired_bindings)) {
        why = "graphics shader uses retired descriptor bindings";
        return VK_NULL_HANDLE;
    }
    const bool lib_native = graphics_stages_native(d.stages, d.stage_count); // before any Vulkan call
    struct StageMappingSlot {
        uint8_t key = 0;
        VkDescriptorSetAndBindingMappingEXT maps[kHeapMappingCountMax];
        VkShaderDescriptorSetAndBindingMappingInfoEXT info{
            VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT};
    };
    StageMappingSlot stage_maps[4];
    uint32_t stage_map_count = 0;
    auto mapping_for_stage =
        [&](const HeapGraphicsPipeline::Stage& s) -> VkShaderDescriptorSetAndBindingMappingInfoEXT* {
        const bool native = stage_native_v1(s);
        const bool key = native;
        for (uint32_t i = 0; i < stage_map_count; ++i)
            if (stage_maps[i].key == key)
                return &stage_maps[i].info;
        StageMappingSlot& slot = stage_maps[stage_map_count++];
        slot.key = key;
        slot.info.mappingCount = heap_mappings(slot.maps, native);
        slot.info.pMappings = slot.maps;
        return &slot.info;
    };
    VkShaderModule mods[4] = {};
    VkPipelineShaderStageCreateInfo st[4]{};
    VkSpecializationInfo spec[4]{};
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss[4]{};
    std::vector<VkSpecializationMapEntry> entries[4];
    std::vector<uint32_t> values[4];
    auto destroy = [&] {
        for (VkShaderModule m : mods)
            if (m)
                vkDestroyShaderModule(device_, m, nullptr);
    };
    size_t largest = 0;
    for (uint32_t i = 0; i < d.stage_count; ++i) {
        const HeapGraphicsPipeline::Stage& s = d.stages[i];
        largest = std::max(largest, s.spirv->size());
        if (!create_guarded_module(*s.spirv, mods[i], why)) {
            destroy();
            return VK_NULL_HANDLE;
        }
        if (s.specialisation)
            for (auto [id, v] : *s.specialisation) {
                entries[i].push_back({id, uint32_t(values[i].size() * 4), 4});
                values[i].push_back(v);
            }
        spec[i] = {uint32_t(entries[i].size()), entries[i].data(), values[i].size() * 4, values[i].data()};
        VkShaderDescriptorSetAndBindingMappingInfoEXT* stage_mi = mapping_for_stage(s);
        st[i].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        st[i].pNext = stage_mi;
        st[i].stage = s.stage;
        st[i].module = mods[i];
        st[i].pName = "main";
        st[i].pSpecializationInfo = entries[i].empty() ? nullptr : &spec[i];
        st[i].flags = s.full_subgroups ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0;
        if (s.required_subgroup_size) {
            rss[i] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, stage_mi,
                      s.required_subgroup_size};
            st[i].pNext = &rss[i];
        }
    }
    VkPipelineTessellationStateCreateInfo ts{VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO};
    ts.patchControlPoints = d.patch_control_points;
    VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.depthClampEnable = (caps_.depth_clip_enable_ext || d.depth_clamp_enable) ? VK_TRUE : VK_FALSE;
    rs.polygonMode = d.polygon_mode;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_CLOCKWISE;
    rs.lineWidth = 1.0f;
    VkPipelineRasterizationDepthClipStateCreateInfoEXT depth_clip{
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT};
    if (caps_.depth_clip_enable_ext) {
        depth_clip.depthClipEnable = d.depth_clamp_enable ? VK_FALSE : VK_TRUE;
        depth_clip.pNext = rs.pNext;
        rs.pNext = &depth_clip;
    }
    VkPipelineRasterizationConservativeStateCreateInfoEXT cons{
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT};
    if (d.conservative_raster == 1u) {
        cons.conservativeRasterizationMode = VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT;
        cons.pNext = rs.pNext;
        rs.pNext = &cons;
    }
    const VkPipelineDynamicStateCreateInfo dyn = library_dynamic_state(kPreRasterDyns, vrs());
    const bool capture = capture_out != nullptr && caps_.pipeline_binary;
    VkGraphicsPipelineLibraryCreateInfoEXT gpl{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT};
    gpl.flags = VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT;
    VkPipelineCreateFlags2CreateInfo f2{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO, &gpl};
    f2.flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT | VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR |
               (capture ? VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR : 0ull);
    VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &f2};
    gi.stageCount = d.stage_count;
    gi.pStages = st;
    gi.pTessellationState = d.patch_control_points ? &ts : nullptr;
    gi.pViewportState = &vps;
    gi.pRasterizationState = &rs;
    gi.pDynamicState = &dyn;
    const VkPipelineCache use_cache = capture ? VK_NULL_HANDLE : cache;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (!capture && (in_cache || largest >= memory::HeavyCompileLock::words)) {
        f2.flags |= VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
        const VkResult r = prepare_stats::timed(prepare_stats::Bucket::driver_create, [&] { return vkCreateGraphicsPipelines(device_, use_cache, 1, &gi, nullptr, &pipe); });
        f2.flags &= ~VkPipelineCreateFlags2(VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT);
        if (in_cache)
            *in_cache = r == VK_SUCCESS;
        if (r == VK_SUCCESS) {
            destroy();
            return note_pipeline_native(pipe, lib_native, /*shader_library=*/true);
        }
        pipe = VK_NULL_HANDLE;
    } else if (in_cache) {
        *in_cache = false;
    }
    memory::HeavyCompileLock compile_lock(largest, name, memory::heavy_compile_ticket);
    if (VkResult r = prepare_stats::timed(prepare_stats::Bucket::driver_create, [&] { return vkCreateGraphicsPipelines(device_, use_cache, 1, &gi, nullptr, &pipe); }); r != VK_SUCCESS) {
        why = "vkCreateGraphicsPipelines (GPL PR) failed (" + std::to_string(int(r)) + ")";
        pipe = VK_NULL_HANDLE;
    }
    compile_lock.release();
    destroy();
    if (pipe && capture)
        extract_and_release_binaries(pipe, *capture_out);
    return note_pipeline_native(pipe, lib_native, /*shader_library=*/true);
}

VkPipeline VkDeviceContext::restore_gpl_pre_raster_impl(const GplPreRasterDesc& d,
                                                   const std::vector<PipelineBinaryBlob>& blobs, std::string& why) {
    if (d.conservative_raster == 1u && !caps_.conservative_raster) {
        why = "conservative rasterisation, and " + gpu_name_ + " lacks VK_EXT_conservative_rasterization";
        return VK_NULL_HANDLE;
    }
    std::vector<VkPipelineBinaryKHR> handles;
    if (!create_binary_handles(blobs, handles, why))
        return VK_NULL_HANDLE;
    if (std::any_of(d.stages, d.stages + d.stage_count, stage_uses_retired_bindings)) {
        why = "graphics shader uses retired descriptor bindings";
        return VK_NULL_HANDLE;
    }
    const bool lib_native = graphics_stages_native(d.stages, d.stage_count); // before any Vulkan call
    struct StageMappingSlot {
        uint8_t key = 0;
        VkDescriptorSetAndBindingMappingEXT maps[kHeapMappingCountMax];
        VkShaderDescriptorSetAndBindingMappingInfoEXT info{
            VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT};
    };
    StageMappingSlot stage_maps[4];
    uint32_t stage_map_count = 0;
    auto mapping_for_stage =
        [&](const HeapGraphicsPipeline::Stage& s) -> VkShaderDescriptorSetAndBindingMappingInfoEXT* {
        const bool native = stage_native_v1(s);
        const bool key = native;
        for (uint32_t i = 0; i < stage_map_count; ++i)
            if (stage_maps[i].key == key)
                return &stage_maps[i].info;
        StageMappingSlot& slot = stage_maps[stage_map_count++];
        slot.key = key;
        slot.info.mappingCount = heap_mappings(slot.maps, native);
        slot.info.pMappings = slot.maps;
        return &slot.info;
    };
    VkPipelineShaderStageCreateInfo st[4]{};
    VkSpecializationInfo spec[4]{};
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss[4]{};
    std::vector<VkSpecializationMapEntry> entries[4];
    std::vector<uint32_t> values[4];
    for (uint32_t i = 0; i < d.stage_count; ++i) {
        const HeapGraphicsPipeline::Stage& s = d.stages[i];
        if (s.specialisation)
            for (auto [id, v] : *s.specialisation) {
                entries[i].push_back({id, uint32_t(values[i].size() * 4), 4});
                values[i].push_back(v);
            }
        spec[i] = {uint32_t(entries[i].size()), entries[i].data(), values[i].size() * 4, values[i].data()};
        VkShaderDescriptorSetAndBindingMappingInfoEXT* stage_mi = mapping_for_stage(s);
        st[i].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        st[i].pNext = stage_mi;
        st[i].stage = s.stage;
        st[i].module = VK_NULL_HANDLE;
        st[i].pName = "main";
        st[i].pSpecializationInfo = entries[i].empty() ? nullptr : &spec[i];
        st[i].flags = s.full_subgroups ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0;
        if (s.required_subgroup_size) {
            rss[i] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, stage_mi,
                      s.required_subgroup_size};
            st[i].pNext = &rss[i];
        }
    }
    VkPipelineTessellationStateCreateInfo ts{VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO};
    ts.patchControlPoints = d.patch_control_points;
    VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.depthClampEnable = (caps_.depth_clip_enable_ext || d.depth_clamp_enable) ? VK_TRUE : VK_FALSE;
    rs.polygonMode = d.polygon_mode;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_CLOCKWISE;
    rs.lineWidth = 1.0f;
    VkPipelineRasterizationDepthClipStateCreateInfoEXT depth_clip{
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT};
    if (caps_.depth_clip_enable_ext) {
        depth_clip.depthClipEnable = d.depth_clamp_enable ? VK_FALSE : VK_TRUE;
        depth_clip.pNext = rs.pNext;
        rs.pNext = &depth_clip;
    }
    VkPipelineRasterizationConservativeStateCreateInfoEXT cons{
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT};
    if (d.conservative_raster == 1u) {
        cons.conservativeRasterizationMode = VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT;
        cons.pNext = rs.pNext;
        rs.pNext = &cons;
    }
    const VkPipelineDynamicStateCreateInfo dyn = library_dynamic_state(kPreRasterDyns, vrs());
    VkPipelineBinaryInfoKHR pbi{VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR};
    pbi.binaryCount = uint32_t(handles.size());
    pbi.pPipelineBinaries = handles.data();
    VkGraphicsPipelineLibraryCreateInfoEXT gpl{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT, &pbi};
    gpl.flags = VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT;
    VkPipelineCreateFlags2CreateInfo f2{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO, &gpl};
    f2.flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT | VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR;
    VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &f2};
    gi.stageCount = d.stage_count;
    gi.pStages = st;
    gi.pTessellationState = d.patch_control_points ? &ts : nullptr;
    gi.pViewportState = &vps;
    gi.pRasterizationState = &rs;
    gi.pDynamicState = &dyn;
    VkPipeline pipe = VK_NULL_HANDLE;
    const VkResult r = prepare_stats::timed(prepare_stats::Bucket::driver_restore, [&] { return vkCreateGraphicsPipelines(device_, VK_NULL_HANDLE, 1, &gi, nullptr, &pipe); });
    destroy_binary_handles(handles);
    if (r != VK_SUCCESS) {
        why = "vkCreateGraphicsPipelines (GPL PR binary restore) failed (" + std::to_string(int(r)) + ")";
        return VK_NULL_HANDLE;
    }
    return note_pipeline_native(pipe, lib_native, /*shader_library=*/true);
}

VkPipeline VkDeviceContext::create_gpl_fragment_shader_impl(const GplFragmentShaderDesc& d, std::string& why,
                                                       VkPipelineCache cache, bool* in_cache, std::string_view name,
                                                       std::vector<PipelineBinaryBlob>* capture_out) {
    VkDescriptorSetAndBindingMappingEXT maps[kHeapMappingCountMax];
    VkShaderDescriptorSetAndBindingMappingInfoEXT mi{
        VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT};
    if (d.has_stage && stage_uses_retired_bindings(d.stage)) {
        why = "fragment shader uses retired descriptor bindings";
        return VK_NULL_HANDLE;
    }
    mi.mappingCount = heap_mappings(maps, d.has_stage && stage_native_v1(d.stage));
    mi.pMappings = maps;
    VkShaderModule mod = VK_NULL_HANDLE;
    VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    VkSpecializationInfo spec{};
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss{};
    std::vector<VkSpecializationMapEntry> entries;
    std::vector<uint32_t> values;
    size_t words = 0;
    if (d.has_stage) {
        const HeapGraphicsPipeline::Stage& s = d.stage;
        words = s.spirv->size();
        if (!create_guarded_module(*s.spirv, mod, why)) {
            return VK_NULL_HANDLE;
        }
        if (s.specialisation)
            for (auto [id, v] : *s.specialisation) {
                entries.push_back({id, uint32_t(values.size() * 4), 4});
                values.push_back(v);
            }
        spec = {uint32_t(entries.size()), entries.data(), values.size() * 4, values.data()};
        st.pNext = &mi;
        st.stage = s.stage;
        st.module = mod;
        st.pName = "main";
        st.pSpecializationInfo = entries.empty() ? nullptr : &spec;
        st.flags = s.full_subgroups ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0;
        if (s.required_subgroup_size) {
            rss = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, &mi,
                   s.required_subgroup_size};
            st.pNext = &rss;
        }
    }
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = d.samples;
    ms.sampleShadingEnable = d.sample_shading ? VK_TRUE : VK_FALSE;
    ms.minSampleShading = d.min_sample_shading;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    const VkPipelineDynamicStateCreateInfo dyn = library_dynamic_state(kFragmentShaderDyns, vrs());
    const bool capture = d.has_stage && capture_out != nullptr && caps_.pipeline_binary;
    VkGraphicsPipelineLibraryCreateInfoEXT gpl{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT};
    gpl.flags = VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT;
    VkPipelineCreateFlags2CreateInfo f2{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO, &gpl};
    f2.flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT | VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR |
               (capture ? VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR : 0ull);
    VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &f2};
    gi.stageCount = d.has_stage ? 1u : 0u;
    gi.pStages = d.has_stage ? &st : nullptr;
    gi.pMultisampleState = &ms;
    gi.pDepthStencilState = &ds;
    gi.pDynamicState = &dyn;
    const VkPipelineCache use_cache = capture ? VK_NULL_HANDLE : cache;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (!capture && d.has_stage && (in_cache || words >= memory::HeavyCompileLock::words)) {
        f2.flags |= VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
        const VkResult r = prepare_stats::timed(prepare_stats::Bucket::driver_create, [&] { return vkCreateGraphicsPipelines(device_, use_cache, 1, &gi, nullptr, &pipe); });
        f2.flags &= ~VkPipelineCreateFlags2(VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT);
        if (in_cache)
            *in_cache = r == VK_SUCCESS;
        if (r == VK_SUCCESS) {
            if (mod)
                vkDestroyShaderModule(device_, mod, nullptr);
            return note_pipeline_native(pipe, d.has_stage && stage_native_v1(d.stage),
                                        /*shader_library=*/d.has_stage && !d.descriptor_free);
        }
        pipe = VK_NULL_HANDLE;
    } else if (in_cache) {
        *in_cache = !d.has_stage;
    }
    memory::HeavyCompileLock compile_lock(words, name, memory::heavy_compile_ticket);
    if (VkResult r = prepare_stats::timed(prepare_stats::Bucket::driver_create, [&] { return vkCreateGraphicsPipelines(device_, use_cache, 1, &gi, nullptr, &pipe); }); r != VK_SUCCESS) {
        why = "vkCreateGraphicsPipelines (GPL FS) failed (" + std::to_string(int(r)) + ")";
        pipe = VK_NULL_HANDLE;
    }
    compile_lock.release();
    if (mod)
        vkDestroyShaderModule(device_, mod, nullptr);
    if (pipe && capture)
        extract_and_release_binaries(pipe, *capture_out);
    return note_pipeline_native(pipe, d.has_stage && stage_native_v1(d.stage),
                                /*shader_library=*/d.has_stage && !d.descriptor_free);
}

VkPipeline VkDeviceContext::restore_gpl_fragment_shader_impl(const GplFragmentShaderDesc& d,
                                                        const std::vector<PipelineBinaryBlob>& blobs,
                                                        std::string& why) {
    if (!d.has_stage) {
        why = "depth-only fragment library has no binary";
        return VK_NULL_HANDLE;
    }
    std::vector<VkPipelineBinaryKHR> handles;
    if (!create_binary_handles(blobs, handles, why))
        return VK_NULL_HANDLE;
    VkDescriptorSetAndBindingMappingEXT maps[kHeapMappingCountMax];
    VkShaderDescriptorSetAndBindingMappingInfoEXT mi{
        VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT};
    if (d.has_stage && stage_uses_retired_bindings(d.stage)) {
        why = "fragment shader uses retired descriptor bindings";
        return VK_NULL_HANDLE;
    }
    mi.mappingCount = heap_mappings(maps, d.has_stage && stage_native_v1(d.stage));
    mi.pMappings = maps;
    std::vector<VkSpecializationMapEntry> entries;
    std::vector<uint32_t> values;
    const HeapGraphicsPipeline::Stage& s = d.stage;
    if (s.specialisation)
        for (auto [id, v] : *s.specialisation) {
            entries.push_back({id, uint32_t(values.size() * 4), 4});
            values.push_back(v);
        }
    VkSpecializationInfo spec{uint32_t(entries.size()), entries.data(), values.size() * 4, values.data()};
    VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    st.pNext = &mi;
    st.stage = s.stage;
    st.module = VK_NULL_HANDLE;
    st.pName = "main";
    st.pSpecializationInfo = entries.empty() ? nullptr : &spec;
    st.flags = s.full_subgroups ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0;
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss{};
    if (s.required_subgroup_size) {
        rss = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, &mi,
               s.required_subgroup_size};
        st.pNext = &rss;
    }
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = d.samples;
    ms.sampleShadingEnable = d.sample_shading ? VK_TRUE : VK_FALSE;
    ms.minSampleShading = d.min_sample_shading;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    const VkPipelineDynamicStateCreateInfo dyn = library_dynamic_state(kFragmentShaderDyns, vrs());
    VkPipelineBinaryInfoKHR pbi{VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR};
    pbi.binaryCount = uint32_t(handles.size());
    pbi.pPipelineBinaries = handles.data();
    VkGraphicsPipelineLibraryCreateInfoEXT gpl{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT, &pbi};
    gpl.flags = VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT;
    VkPipelineCreateFlags2CreateInfo f2{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO, &gpl};
    f2.flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT | VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR;
    VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &f2};
    gi.stageCount = 1;
    gi.pStages = &st;
    gi.pMultisampleState = &ms;
    gi.pDepthStencilState = &ds;
    gi.pDynamicState = &dyn;
    VkPipeline pipe = VK_NULL_HANDLE;
    const VkResult r = prepare_stats::timed(prepare_stats::Bucket::driver_restore, [&] { return vkCreateGraphicsPipelines(device_, VK_NULL_HANDLE, 1, &gi, nullptr, &pipe); });
    destroy_binary_handles(handles);
    if (r != VK_SUCCESS) {
        why = "vkCreateGraphicsPipelines (GPL FS binary restore) failed (" + std::to_string(int(r)) + ")";
        return VK_NULL_HANDLE;
    }
    return note_pipeline_native(pipe, d.has_stage && stage_native_v1(d.stage),
                                /*shader_library=*/d.has_stage && !d.descriptor_free);
}

VkPipeline VkDeviceContext::create_gpl_fragment_output(const GplFragmentOutputDesc& d, std::string& why) {
    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ri.colorAttachmentCount = d.color_format_count;
    ri.pColorAttachmentFormats = d.color_formats;
    ri.depthAttachmentFormat = d.depth_format;
    ri.stencilAttachmentFormat = d.stencil_format;
    VkSampleMask sample_mask = d.sample_mask;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = d.samples;
    ms.alphaToCoverageEnable = (!caps_.eds3_fo_dynamic && d.alpha_to_coverage) ? VK_TRUE : VK_FALSE;
    ms.pSampleMask = caps_.eds3_sample_mask ? nullptr : &sample_mask;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.logicOpEnable = (!caps_.eds3_fo_dynamic && d.logic_op_enable) ? VK_TRUE : VK_FALSE;
    cb.logicOp = caps_.eds2_logic_op ? VK_LOGIC_OP_NO_OP : d.logic_op;
    cb.attachmentCount = d.color_format_count;
    cb.pAttachments = d.attachments;
    VkDynamicState dyn_states[8];
    uint32_t dyn_count = 0;
    dyn_states[dyn_count++] = VK_DYNAMIC_STATE_BLEND_CONSTANTS;
    if (caps_.eds3_fo_dynamic) {
        dyn_states[dyn_count++] = VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT;
        dyn_states[dyn_count++] = VK_DYNAMIC_STATE_LOGIC_OP_ENABLE_EXT;
        dyn_states[dyn_count++] = VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT;
        dyn_states[dyn_count++] = VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT;
        dyn_states[dyn_count++] = VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT;
        if (caps_.eds2_logic_op)
            dyn_states[dyn_count++] = VK_DYNAMIC_STATE_LOGIC_OP_EXT;
        if (caps_.eds3_sample_mask)
            dyn_states[dyn_count++] = VK_DYNAMIC_STATE_SAMPLE_MASK_EXT;
    }
    VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dyn.dynamicStateCount = dyn_count;
    dyn.pDynamicStates = dyn_states;
    VkGraphicsPipelineLibraryCreateInfoEXT gpl{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT, &ri};
    gpl.flags = VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT;
    VkPipelineCreateFlags2CreateInfo f2{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO, &gpl};
    f2.flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT | VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR;
    VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &f2};
    gi.pMultisampleState = &ms;
    gi.pColorBlendState = &cb;
    gi.pDynamicState = &dyn;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (VkResult r = prepare_stats::timed(prepare_stats::Bucket::driver_other, [&] { return vkCreateGraphicsPipelines(device_, VK_NULL_HANDLE, 1, &gi, nullptr, &pipe); }); r != VK_SUCCESS) {
        why = "vkCreateGraphicsPipelines (GPL FO) failed (" + std::to_string(int(r)) + ")";
        return VK_NULL_HANDLE;
    }
    return note_pipeline_native(pipe, false);
}

VkPipeline VkDeviceContext::link_gpl_pipeline_impl(const VkPipeline* libs, uint32_t lib_count, std::string& why) {
    VkPipelineLibraryCreateInfoKHR li{VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR};
    li.libraryCount = lib_count;
    li.pLibraries = libs;
    VkPipelineCreateFlags2CreateInfo f2{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO, &li};
    f2.flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT;
    VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &f2};
    VkPipeline pipe = VK_NULL_HANDLE;
    if (VkResult r = prepare_stats::timed(prepare_stats::Bucket::driver_other, [&] { return vkCreateGraphicsPipelines(device_, VK_NULL_HANDLE, 1, &gi, nullptr, &pipe); }); r != VK_SUCCESS) {
        why = "vkCreateGraphicsPipelines (GPL link) failed (" + std::to_string(int(r)) + ")";
        return VK_NULL_HANDLE;
    }
    return note_pipeline_native(pipe, linked_libraries_native(libs, lib_count));
}

const std::vector<uint32_t>& VkDeviceContext::quad_sample_mask_helper_spirv() {
    std::call_once(quad_sample_mask_helper_once_, [&] {
        // Minimal SPIR-V 1.6 fragment shader for depth-only draws with OMSetSampleMaskX:
        // reads FragCoord.xy and uint64_t quad_sample_mask at PushConstant offset 144, computes
        // lane = (px & 1) | ((py & 1) << 1) (AMD GFX10.3 PA_SC_AA_MASK_X0Y0_X1Y0 / X0Y1_X1Y1),
        // demotes if (pixel_mask & SampleMaskIn[0]) == 0 (suppressing late depth/stencil writes),
        // and exports SampleMask[0] = pixel_mask for partial MSAA masks.
        std::vector<uint32_t>& w = quad_sample_mask_helper_spirv_;
        w.reserve(160);
        auto emit = [&](uint32_t op, std::initializer_list<uint32_t> args) {
            w.push_back((uint32_t(args.size() + 1) << 16) | op);
            w.insert(w.end(), args.begin(), args.end());
        };
        uint32_t next_id = 1;
        auto id = [&]() { return next_id++; };

        const uint32_t main_fn = id();
        const uint32_t v_fc = id(), v_pc = id(), v_sm_in = id(), v_sm_out = id();
        const uint32_t t_void = id(), t_fn = id(), t_bool = id(), t_u32 = id(), t_u64 = id();
        const uint32_t t_f32 = id(), t_v4f32 = id(), t_arr_u32_1 = id(), t_pc = id();
        const uint32_t c0 = id(), c1 = id(), c4 = id(), cffff = id();
        const uint32_t p_in_v4f32 = id(), p_pc_st = id(), p_pc_u64 = id();
        const uint32_t p_in_arr = id(), p_in_u32 = id(), p_out_arr = id(), p_out_u32 = id();
        const uint32_t lbl_entry = id(), lbl_kill = id(), lbl_merge = id();
        const uint32_t fc = id(), fx = id(), fy = id(), ux = id(), uy = id();
        const uint32_t px = id(), py = id(), py2 = id(), lane = id(), shift = id();
        const uint32_t p_qm = id(), qm = id(), shifted = id(), lo32 = id(), pm = id();
        const uint32_t p_smi = id(), smi = id(), live = id(), keep = id(), p_smo = id();

        // Header: magic, SPIR-V 1.6, generator 0, bound, schema 0.
        w.push_back(0x07230203u);
        w.push_back(0x00010600u);
        w.push_back(0u);
        w.push_back(next_id);
        w.push_back(0u);

        emit(17 /*OpCapability*/, {1 /*Shader*/});
        emit(17 /*OpCapability*/, {11 /*Int64*/});
        emit(17 /*OpCapability*/, {5379 /*DemoteToHelperInvocation*/});
        emit(14 /*OpMemoryModel*/, {0 /*Logical*/, 1 /*GLSL450*/});
        emit(15 /*OpEntryPoint*/, {4 /*Fragment*/, main_fn, 0x6e69616du /*"main"*/, 0u, v_fc, v_pc, v_sm_in, v_sm_out});
        emit(16 /*OpExecutionMode*/, {main_fn, 7 /*OriginUpperLeft*/});

        emit(71 /*OpDecorate*/, {v_fc, 11 /*BuiltIn*/, 15 /*FragCoord*/});
        emit(71 /*OpDecorate*/, {t_pc, 2 /*Block*/});
        emit(72 /*OpMemberDecorate*/, {t_pc, 0u, 35 /*Offset*/, kQuadSampleMaskPushOffset});
        emit(71 /*OpDecorate*/, {v_sm_in, 11 /*BuiltIn*/, 20 /*SampleMask*/});
        emit(71 /*OpDecorate*/, {v_sm_in, 14 /*Flat*/});
        emit(71 /*OpDecorate*/, {v_sm_out, 11 /*BuiltIn*/, 20 /*SampleMask*/});

        emit(19 /*OpTypeVoid*/, {t_void});
        emit(33 /*OpTypeFunction*/, {t_fn, t_void});
        emit(20 /*OpTypeBool*/, {t_bool});
        emit(21 /*OpTypeInt*/, {t_u32, 32u, 0u});
        emit(21 /*OpTypeInt*/, {t_u64, 64u, 0u});
        emit(22 /*OpTypeFloat*/, {t_f32, 32u});
        emit(23 /*OpTypeVector*/, {t_v4f32, t_f32, 4u});
        emit(43 /*OpConstant*/, {t_u32, c0, 0u});
        emit(43 /*OpConstant*/, {t_u32, c1, 1u});
        emit(43 /*OpConstant*/, {t_u32, c4, 4u});
        emit(43 /*OpConstant*/, {t_u32, cffff, 0xFFFFu});
        emit(28 /*OpTypeArray*/, {t_arr_u32_1, t_u32, c1});
        emit(30 /*OpTypeStruct*/, {t_pc, t_u64});
        emit(32 /*OpTypePointer*/, {p_in_v4f32, 1 /*Input*/, t_v4f32});
        emit(32 /*OpTypePointer*/, {p_pc_st, 9 /*PushConstant*/, t_pc});
        emit(32 /*OpTypePointer*/, {p_pc_u64, 9 /*PushConstant*/, t_u64});
        emit(32 /*OpTypePointer*/, {p_in_arr, 1 /*Input*/, t_arr_u32_1});
        emit(32 /*OpTypePointer*/, {p_in_u32, 1 /*Input*/, t_u32});
        emit(32 /*OpTypePointer*/, {p_out_arr, 3 /*Output*/, t_arr_u32_1});
        emit(32 /*OpTypePointer*/, {p_out_u32, 3 /*Output*/, t_u32});

        emit(59 /*OpVariable*/, {p_in_v4f32, v_fc, 1 /*Input*/});
        emit(59 /*OpVariable*/, {p_pc_st, v_pc, 9 /*PushConstant*/});
        emit(59 /*OpVariable*/, {p_in_arr, v_sm_in, 1 /*Input*/});
        emit(59 /*OpVariable*/, {p_out_arr, v_sm_out, 3 /*Output*/});

        emit(54 /*OpFunction*/, {t_void, main_fn, 0u, t_fn});
        emit(248 /*OpLabel*/, {lbl_entry});
        emit(61 /*OpLoad*/, {t_v4f32, fc, v_fc});
        emit(81 /*OpCompositeExtract*/, {t_f32, fx, fc, 0u});
        emit(81 /*OpCompositeExtract*/, {t_f32, fy, fc, 1u});
        emit(109 /*OpConvertFToU*/, {t_u32, ux, fx});
        emit(109 /*OpConvertFToU*/, {t_u32, uy, fy});
        emit(199 /*OpBitwiseAnd*/, {t_u32, px, ux, c1});
        emit(199 /*OpBitwiseAnd*/, {t_u32, py, uy, c1});
        emit(196 /*OpShiftLeftLogical*/, {t_u32, py2, py, c1});
        emit(197 /*OpBitwiseOr*/, {t_u32, lane, px, py2});
        emit(196 /*OpShiftLeftLogical*/, {t_u32, shift, lane, c4});
        emit(65 /*OpAccessChain*/, {p_pc_u64, p_qm, v_pc, c0});
        emit(61 /*OpLoad*/, {t_u64, qm, p_qm});
        emit(194 /*OpShiftRightLogical*/, {t_u64, shifted, qm, shift});
        emit(113 /*OpUConvert*/, {t_u32, lo32, shifted});
        emit(199 /*OpBitwiseAnd*/, {t_u32, pm, lo32, cffff});
        emit(65 /*OpAccessChain*/, {p_in_u32, p_smi, v_sm_in, c0});
        emit(61 /*OpLoad*/, {t_u32, smi, p_smi});
        emit(199 /*OpBitwiseAnd*/, {t_u32, live, pm, smi});
        emit(171 /*OpINotEqual*/, {t_bool, keep, live, c0});
        emit(247 /*OpSelectionMerge*/, {lbl_merge, 0u});
        emit(250 /*OpBranchConditional*/, {keep, lbl_merge, lbl_kill});
        emit(248 /*OpLabel*/, {lbl_kill});
        emit(5380 /*OpDemoteToHelperInvocation*/, {});
        emit(249 /*OpBranch*/, {lbl_merge});
        emit(248 /*OpLabel*/, {lbl_merge});
        emit(65 /*OpAccessChain*/, {p_out_u32, p_smo, v_sm_out, c0});
        emit(62 /*OpStore*/, {p_smo, pm});
        emit(253 /*OpReturn*/, {});
        emit(56 /*OpFunctionEnd*/, {});
    });
    return quad_sample_mask_helper_spirv_;
}

} // namespace host::gfx

namespace host::gfx {
// DIAGNOSTIC (perf-frametime): prints every statistic of every executable of `pipe` (GFX_PIPELINE_STATS_HASHES).
void dump_pipeline_exec_stats(VkDevice device, VkPipeline pipe, uint64_t hash) {
    auto get_props = reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(
        vkGetDeviceProcAddr(device, "vkGetPipelineExecutablePropertiesKHR"));
    auto get_stats = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(
        vkGetDeviceProcAddr(device, "vkGetPipelineExecutableStatisticsKHR"));
    if (!get_props || !get_stats || !pipe)
        return;
    VkPipelineInfoKHR pi{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, nullptr, pipe};
    uint32_t n = 0;
    get_props(device, &pi, &n, nullptr);
    std::vector<VkPipelineExecutablePropertiesKHR> props(n, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
    get_props(device, &pi, &n, props.data());
    for (uint32_t e = 0; e < n; ++e) {
        VkPipelineExecutableInfoKHR ei{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, nullptr, pipe, e};
        uint32_t sn = 0;
        get_stats(device, &ei, &sn, nullptr);
        std::vector<VkPipelineExecutableStatisticKHR> st(sn, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
        get_stats(device, &ei, &sn, st.data());
        std::string line;
        for (const auto& s : st) {
            char buf[160];
            switch (s.format) {
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
                std::snprintf(buf, sizeof buf, "%s=%u; ", s.name, unsigned(s.value.b32));
                break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
                std::snprintf(buf, sizeof buf, "%s=%lld; ", s.name, static_cast<long long>(s.value.i64));
                break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
                std::snprintf(buf, sizeof buf, "%s=%llu; ", s.name, static_cast<unsigned long long>(s.value.u64));
                break;
            default:
                std::snprintf(buf, sizeof buf, "%s=%g; ", s.name, s.value.f64);
            }
            line += buf;
        }
        std::fprintf(stderr, "[gfx] pipeline_stats: hash=%016llx exe=%u name=\"%s\" subgroup=%u %s\n",
                     static_cast<unsigned long long>(hash), e, props[e].name, props[e].subgroupSize, line.c_str());
    }
}
} // namespace host::gfx

namespace host::gfx {
// ---- gate 69: census twins of graphics pipeline libraries (GFX_CENSUS_GFX, pass 53's GPL-linked pipelines) ----
namespace {
template <typename Desc> bool census_instrument_stages(Desc& d, std::vector<uint32_t>* mods, uint32_t n,
                                                       HeapGraphicsPipeline::Stage* stages, std::string& why) {
    for (uint32_t i = 0; i < n; ++i) {
        if (!stages[i].spirv) {
            why = "no SPIR-V";
            return false;
        }
        mods[i] = *stages[i].spirv;
        if (!xlat::instrument_census(mods[i], why))
            return false;
        stages[i].spirv = &mods[i];
    }
    (void)d;
    return true;
}
} // namespace
void VkDeviceContext::census_pr_twin(const GplPreRasterDesc& d, VkPipeline lib) {
    if (!lib || !census::enabled() || !census::gfx_scope_wanted())
        return;
    GplPreRasterDesc c = d;
    std::vector<uint32_t> mods[4];
    std::string why;
    VkPipeline t = VK_NULL_HANDLE;
    if (census_instrument_stages(c, mods, c.stage_count, c.stages, why))
        t = create_gpl_pre_raster_impl(c, why, VK_NULL_HANDLE, nullptr, "census pre-raster", nullptr);
    if (t)
        census::lib_register(reinterpret_cast<uint64_t>(lib), reinterpret_cast<uint64_t>(t));
    std::fprintf(stderr, "[gfx] census GPL pre-raster twin: %s%s\n", t ? "built" : "not built: ", t ? "" : why.c_str());
}
void VkDeviceContext::census_fs_twin(const GplFragmentShaderDesc& d, VkPipeline lib) {
    if (!lib || !census::enabled() || !d.has_stage || !census::gfx_scope_wanted())
        return;
    GplFragmentShaderDesc c = d;
    std::vector<uint32_t> mods[1];
    std::string why;
    VkPipeline t = VK_NULL_HANDLE;
    if (census_instrument_stages(c, mods, 1, &c.stage, why))
        t = create_gpl_fragment_shader_impl(c, why, VK_NULL_HANDLE, nullptr, "census fragment", nullptr);
    if (t)
        census::lib_register(reinterpret_cast<uint64_t>(lib), reinterpret_cast<uint64_t>(t));
    std::fprintf(stderr, "[gfx] census GPL fragment twin: %s%s\n", t ? "built" : "not built: ", t ? "" : why.c_str());
}
VkPipeline VkDeviceContext::create_gpl_pre_raster(const GplPreRasterDesc& d, std::string& why, VkPipelineCache cache,
                                                  bool* in_cache, std::string_view name,
                                                  std::vector<PipelineBinaryBlob>* capture_out) {
    const VkPipeline lib = create_gpl_pre_raster_impl(d, why, cache, in_cache, name, capture_out);
    if (__builtin_expect(census::enabled(), 0))
        census_pr_twin(d, lib);
    return lib;
}
VkPipeline VkDeviceContext::restore_gpl_pre_raster(const GplPreRasterDesc& d, const std::vector<PipelineBinaryBlob>& blobs,
                                                   std::string& why) {
    const VkPipeline lib = restore_gpl_pre_raster_impl(d, blobs, why);
    if (__builtin_expect(census::enabled(), 0))
        census_pr_twin(d, lib);
    return lib;
}
VkPipeline VkDeviceContext::create_gpl_fragment_shader(const GplFragmentShaderDesc& d, std::string& why,
                                                       VkPipelineCache cache, bool* in_cache, std::string_view name,
                                                       std::vector<PipelineBinaryBlob>* capture_out) {
    const VkPipeline lib = create_gpl_fragment_shader_impl(d, why, cache, in_cache, name, capture_out);
    if (__builtin_expect(census::enabled(), 0))
        census_fs_twin(d, lib);
    return lib;
}
VkPipeline VkDeviceContext::restore_gpl_fragment_shader(const GplFragmentShaderDesc& d,
                                                        const std::vector<PipelineBinaryBlob>& blobs, std::string& why) {
    const VkPipeline lib = restore_gpl_fragment_shader_impl(d, blobs, why);
    if (__builtin_expect(census::enabled(), 0))
        census_fs_twin(d, lib);
    return lib;
}
VkPipeline VkDeviceContext::link_gpl_pipeline(const VkPipeline* libs, uint32_t lib_count, std::string& why) {
    const VkPipeline pipe = link_gpl_pipeline_impl(libs, lib_count, why);
    if (__builtin_expect(census::enabled(), 0) && pipe && lib_count <= 8) {
        VkPipeline twin_libs[8];
        bool any = false;
        for (uint32_t i = 0; i < lib_count; ++i) {
            const uint64_t t = census::lib_lookup(reinterpret_cast<uint64_t>(libs[i]));
            twin_libs[i] = t ? reinterpret_cast<VkPipeline>(t) : libs[i];
            any |= t != 0;
        }
        if (any) {
            std::string cwhy;
            const VkPipeline c = link_gpl_pipeline_impl(twin_libs, lib_count, cwhy);
            if (c)
                census::gfx_register(reinterpret_cast<uint64_t>(pipe), reinterpret_cast<uint64_t>(c));
            std::fprintf(stderr, "[gfx] census GPL link twin: %s%s\n", c ? "built" : "not built: ", c ? "" : cwhy.c_str());
        }
    }
    return pipe;
}

} // namespace host::gfx
