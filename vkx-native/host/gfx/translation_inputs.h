#pragma once

// Host-side inputs that shape a GPU program translation (P6): device capability facts, literal-sampler indexing,
// two-payload vertex selection, and rect-list stage selection. Kept in its own translation unit so
// HOST_TRANSLATOR_DIGEST (app/cmake/write_build_stamp.cmake) hashes only what can change emitted SPIR-V or
// specialisation constants, without re-keying translations on unrelated pipeline-management edits in
// d3d12_pipelines.cpp.

#include <cstdint>
#include <vector>

#include "gfx/native_buffer_abi.h"
#include "gfx/translation_provider.h"

namespace host::gfx {

struct XsDevice;

struct RecordedLiteralSampler {
    uint32_t words[4]{};
    uint32_t index = 0;
};

// A literal sampler's four console words (a translation hands them back) to the layer's sampler index: the same
// index device slot 61 gives the same state (translation_provider.h, TranslationContext::sampler_index).
uint32_t literal_sampler_index(XsDevice* dev, const uint32_t words[4]);

TranslationContext make_translation_context(XsDevice* dev, std::vector<RecordedLiteralSampler>* recorded = nullptr);
// Queried robustness, texel-buffer alignment, and descriptor-heap partition capabilities for native buffer lowering.
const NativeBufferCaps& device_native_buffer_caps(const XsDevice* dev) noexcept;

bool reinstall_literal_samplers(XsDevice* dev, const std::vector<RecordedLiteralSampler>& samplers);

inline uint8_t vertex_translation_payload(bool mesh, bool has_gs) noexcept {
    return (!mesh && !has_gs) ? 1u : 0u;
}

// `live`: the pre-rasterisation library's pruned output set (nullptr: every output), applied to its vertex or mesh
// program only.
inline void configure_stage_translation(TranslationContext& tc, ProgramStage stage, uint8_t vertex_payload,
                                        bool rect_list, const InterfaceWords* live = nullptr) noexcept {
    tc.stage = stage;
    tc.payload = stage == ProgramStage::Vertex ? uint32_t(vertex_payload) : 0u;
    tc.rect_list_stage = rect_list && stage == ProgramStage::Vertex;
    tc.prune_outputs = live && (stage == ProgramStage::Vertex || stage == ProgramStage::Mesh);
    tc.live_outputs = tc.prune_outputs ? *live : InterfaceWords{};
}

} // namespace host::gfx
