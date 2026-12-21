// The game's graphics pipeline descriptions, kept for the prebuild's replay (app/src/replay.cpp).
//
// The game builds its warm-up (about 50,000 pipelines through device slot 86) on its own job threads, from
// descriptions in its memory that no file holds. A game run appends each description the first time it builds, with
// its stage programs and its root signature's blob once per hash, to GfxRuntimeConfig::pipeline_capture_path; the
// prebuild reads them back and builds the same descriptions on all cores before the game starts.
//
// File: a header (magic, format version, the sizes of the D3D-level structures stored as bytes, the executable's tag),
// then records of {u32 kind, u32 bytes, payload}, each written with one write(): a tail torn by a killed run is
// ignored on reading. A header of another format, layout or executable starts the file again (capture) or is not
// replayed (read).
#pragma once

#include "gfx/desc/pipeline_desc.h"
#include "os/mapped_file.h"

#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace host::gfx {

// FNV-1a 64-bit hash of a root-signature creation blob, cached once on XsRootSignature at CreateRootSignature
// (GFX-B08).
uint64_t hash_root_signature_blob(const uint8_t* data, size_t size) noexcept;

// After device slot 86 built `desc`: appends it once when GfxRuntimeConfig::pipeline_capture_path is set (the game
// run's state folder); nothing otherwise. `root_blob` is the bound root signature's creation blob. Callers that
// already computed `desc_hash` or `root_hash` may pass them to avoid rehashing on every PSO creation (0: compute).
void capture_graphics_pipeline(const GraphicsPipelineDesc& desc, const std::vector<uint8_t>& root_blob,
                               uint64_t precomputed_desc_hash = 0, uint64_t precomputed_root_hash = 0);
// The same after device slot 62 built a compute description.
void capture_compute_pipeline(const ComputePipelineDesc& desc, const std::vector<uint8_t>& root_blob,
                              uint64_t precomputed_root_hash = 0);

struct CapturedPipeline {
    uint64_t desc_hash = 0; // hash_graphics_pipeline_desc at capture: the replay's rebuilt description must match
    uint64_t root_hash = 0;
    GraphicsPipelineDesc desc; // D3D-level fields and input elements; program references and root to be filled
    uint64_t program_hash[7] = {}, program_size[7] = {}; // vs ps ds hs gs as ms
};
struct CapturedCompute {
    uint64_t desc_hash = 0, root_hash = 0, program_hash = 0, program_size = 0;
    ComputePipelineDesc desc; // node mask and flags; program reference and root to be filled
};
struct PipelineCapture {
    std::string tag;
    std::map<uint64_t, std::vector<uint8_t>> programs, roots; // by hash
    std::vector<CapturedPipeline> pipelines;
    std::vector<CapturedCompute> computes;
    size_t torn_bytes = 0; // a tail left by a killed run, ignored
};
// False with `why` when the file is missing, of another format or layout, or of another executable than `tag`.
bool read_pipeline_capture(const std::string& path, const std::string& tag, PipelineCapture& out, std::string& why);

// Zero-copy indexed view of pipelines.capture: keeps the file bytes in one buffer, maps program/root hashes directly
// into it, and stores only 16-byte record slices for captured graphics pipelines so replay classification does not
// allocate hundreds of thousands of full GraphicsPipelineDesc structs or decode unused input layouts.
struct CaptureSpan {
    const uint8_t* data = nullptr;
    size_t size = 0;
};
// Owns the backing bytes of a PipelineCaptureIndex (read-only MappedFile via host::os to avoid copying
// multi-hundred-MB capture files into anonymous RAM; falls back to an owned vector if mapping fails).
class CaptureStorage {
  public:
    CaptureStorage() = default;
    ~CaptureStorage() = default;
    CaptureStorage(const CaptureStorage&) = delete;
    CaptureStorage& operator=(const CaptureStorage&) = delete;
    CaptureStorage(CaptureStorage&&) noexcept = default;
    CaptureStorage& operator=(CaptureStorage&&) noexcept = default;

    void reset() noexcept;
    void assign_owned(std::vector<uint8_t>&& buf) noexcept;
    void assign_mapped(os::MappedFile&& mapped) noexcept;

    const uint8_t* data() const noexcept { return mapped_.data() ? mapped_.data() : owned_.data(); }
    size_t size() const noexcept { return mapped_.data() ? mapped_.size() : owned_.size(); }

  private:
    os::MappedFile mapped_;
    std::vector<uint8_t> owned_;
};
struct CapturedPipelineSlice {
    size_t offset = 0;
    uint32_t size = 0;
    uint32_t max_shader_size = 0; // clamped max(program_size[0..6]) for LPT ordering
};
struct PipelineCaptureIndex {
    std::string tag;
    CaptureStorage storage;
    std::unordered_map<uint64_t, CaptureSpan> programs, roots;
    std::vector<CapturedPipelineSlice> pipelines;
    std::vector<CapturedCompute> computes;
    size_t torn_bytes = 0;
};
struct CapturedPipelineHeader {
    uint64_t desc_hash = 0;
    uint64_t root_hash = 0;
    uint64_t program_hash[7] = {};
    uint64_t program_size[7] = {};
    D3D12RenderTargetBlendDesc rt0_blend{};
    D3D12RasterizerDesc rasterizer{};
    D3D12SampleDesc sample_desc{1u, 0u};
    uint32_t topology_type = 0;
    D3D12RtFormatArray rt_formats{};
};
bool read_pipeline_capture_index(const std::string& path, const std::string& tag, PipelineCaptureIndex& out,
                                 std::string& why);
bool peek_captured_pipeline_header(const PipelineCaptureIndex& idx, size_t i, CapturedPipelineHeader& out) noexcept;
bool decode_captured_pipeline(const PipelineCaptureIndex& idx, size_t i, CapturedPipeline& out);

// The stage references of a description in capture order (vs ps ds hs gs as ms).
ShaderProgramRef* stage_refs(GraphicsPipelineDesc& d, int i);

} // namespace host::gfx
