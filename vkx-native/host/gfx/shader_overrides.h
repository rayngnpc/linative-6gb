#pragma once

#include "gfx/vk_config.h"

#include <filesystem>
#include <map>
#include <memory>

namespace host::gfx {

// Bit-packed Table 1 descriptor byte offsets carried in the upper 24 bits of `batched_flags` when
// `DiagConfig::kBatchedFlagQueueCountsCompact` (bit 0) is set. Each 8-bit field stores `byte_offset >> 5`
// (32-byte slot index, covering 0x000..0x1fe0); 0 selects the legacy default offset so `batched_flags == 1`
// remains backward-compatible.
inline constexpr uint32_t kDefaultQueueCountsOff = 0x0e0u;
inline constexpr uint32_t kDefaultQueueRowsOff = 0x120u;
inline constexpr uint32_t kDefaultResolveConstantsOff = 0x320u;

constexpr uint32_t batched_queue_counts_off(uint32_t batched_flags) noexcept {
    const uint32_t slot = (batched_flags >> 8u) & 0xffu;
    return slot ? (slot << 5u) : kDefaultQueueCountsOff;
}

constexpr uint32_t batched_queue_rows_off(uint32_t batched_flags) noexcept {
    const uint32_t slot = (batched_flags >> 16u) & 0xffu;
    return slot ? (slot << 5u) : kDefaultQueueRowsOff;
}

constexpr uint32_t batched_resolve_constants_off(uint32_t batched_flags) noexcept {
    const uint32_t slot = (batched_flags >> 24u) & 0xffu;
    return slot ? (slot << 5u) : kDefaultResolveConstantsOff;
}

constexpr uint32_t pack_queue_counts_compact_flags(uint32_t qc_off, uint32_t qr_off, uint32_t rc_off) noexcept {
    const uint32_t qc = (qc_off == kDefaultQueueCountsOff) ? 0u : ((qc_off >> 5u) & 0xffu);
    const uint32_t qr = (qr_off == kDefaultQueueRowsOff) ? 0u : ((qr_off >> 5u) & 0xffu);
    const uint32_t rc = (rc_off == kDefaultResolveConstantsOff) ? 0u : ((rc_off >> 5u) & 0xffu);
    return DiagConfig::kBatchedFlagQueueCountsCompact | (qc << 8u) | (qr << 16u) | (rc << 24u);
}

// An open `shader_overrides.pak` (shader_overrides.cpp): its validated table of contents, with each payload read and
// decompressed on demand by any thread.
class ShaderOverridePack;

// The bytes one override supplies for one variant: its SPIR-V and its `.desc` recipe text (empty when it has none).
struct ShaderOverridePayload {
    std::vector<uint32_t> spirv;
    std::string description;
};

struct ShaderOverride {
    std::string path;
    std::string error;
    std::string desc_error;
    uint64_t digest = 0;
    std::string batched_path;
    std::string batched_error;
    uint64_t batched_digest = 0;
    // Optional multi-PSO uber-kernel family metadata for `.batched.spv` (0 = single-PSO batched only).
    uint64_t batched_family_id = 0;
    uint32_t batched_variant_id = 0;
    uint32_t batched_flags = 0;
    bool builtin = false;
    // A built-in or loose-file override holds its bytes here. A packed override leaves them empty: its bytes stay in
    // `pack` (entry `pack_entry`) until load() asks for them.
    std::vector<uint32_t> spirv;
    std::string description;
    std::vector<uint32_t> batched_spirv;
    std::string batched_description; // optional `.batched.desc` recipe; falls back to `description` when empty
    std::shared_ptr<const ShaderOverridePack> pack;
    uint32_t pack_entry = 0;
    uint64_t spirv_id = 0;
    uint32_t spirv_usize = 0;

    // The SPIR-V (the `.batched.spv` variant when `batched`) and `.desc` text. A packed entry is decompressed here
    // and must reproduce `digest` (`batched_digest`), so a pack rewritten in place never serves bytes other than the
    // ones its cache key names. False with `why` when the variant is absent or invalid or its bytes do not match.
    bool load(bool batched, ShaderOverridePayload& out, std::string& why) const;
};

// The provider reads the same snapshot that scopes its aliases and certification.
struct ShaderOverrides {
    bool enabled = false;
    bool scoped = false;
    uint64_t builtin_digest = 0;
    uint64_t external_digest = 0;
    std::map<uint64_t, ShaderOverride> stages;
    std::string error; // why a present `shader_overrides.pak` was refused (`scoped` is then false)

    void apply(DiagConfig& diag) const;
    OverrideScheduleHint override_schedule_hint(uint64_t hash) const noexcept;
};

ShaderOverrides load_builtin_shader_overrides();
// Built-ins, then `<dir>/shader_overrides.pak` (unless `ignore_pack`), then loose `<16-hex>.spv` files in `dir` (each
// source replaces a hash whole: SPIR-V, `.batched.spv` and `.desc` together). Opening a pack reads only its header and
// table of contents. `dir` may also name a `.pak` file. Every per-stage digest and the effective external digest depend
// only on the active external stages (loose, packed, and loose-over-pack layouts with the same bytes produce identical
// digests).
ShaderOverrides load_shader_overrides(std::string_view dir, bool ignore_pack = false, bool compute_only = false);

// Overlays entries listed in `manifest_tsv` (`<16-hex>\t<spv_path>\t<batched_spv_path>\t<desc_off:desc_len>`,
// optionally followed by `\t<batched_desc_off:batched_desc_len>\t<family_hex>\t<variant_id>:<flags>`) onto
// `overrides`, reading unique SPIR-V files and computing stage digests in parallel on `threads` threads. Updates
// `overrides.external_digest`. False with `error` when any referenced file is missing or malformed.
bool overlay_shader_override_manifest(ShaderOverrides& overrides, const std::filesystem::path& manifest_tsv,
                                      const std::filesystem::path& desc_blob_path, unsigned threads,
                                      std::string& error);

// Writes every external (non-built-in) override of `overrides` to a new pack at `path`, compressing on `threads`
// threads at Zstd `level`; its header holds the loose-file external digest of exactly those entries. False with `error`
// when an override is invalid (a pack holds only loadable entries) or the file cannot be written.
bool write_shader_override_pack(const ShaderOverrides& overrides, const std::filesystem::path& path, unsigned threads,
                                int level, std::string& error);

} // namespace host::gfx
