#pragma once

#include "gfx/translation_provider.h"

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>

namespace host::gfx {

struct DlssRrSpatialBypassEntry {
    uint64_t hash = 0;
    std::string_view name;
    std::span<const uint32_t> spirv;
    std::string_view description;
};

// Returns every build-time compiled console spatial denoiser bypass override (sorted by hash).
std::span<const DlssRrSpatialBypassEntry> all_dlss_rr_spatial_bypasses() noexcept;

// O(log N) lookup by console compute program hash (nullptr when not bypassed under --dlss-rr).
const DlssRrSpatialBypassEntry* find_dlss_rr_spatial_bypass(uint64_t program_hash) noexcept;

inline bool has_dlss_rr_spatial_bypass(uint64_t program_hash) noexcept {
    return find_dlss_rr_spatial_bypass(program_hash) != nullptr;
}

// Builds a ready-to-compile native-v1 ProgramTranslation from `entry`, parsing any literal sampler
// specialization entries declared in `entry.description` and resolving them through `sampler_index`.
bool build_dlss_rr_spatial_bypass_translation(const DlssRrSpatialBypassEntry& entry,
                                              const std::function<uint32_t(const uint32_t[4])>& sampler_index,
                                              ProgramTranslation& out, std::string& why);

} // namespace host::gfx
