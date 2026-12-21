#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

namespace host::gfx::rtx_compat {
// Match the actual Vulkan device, not the launcher's substring filter. Do not
// classify RTX 4000 workstation models or future cards as GeForce 40 series.
constexpr bool affected(uint32_t vendor, std::string_view name) noexcept {
    if (vendor != 0x10de)
        return false;
    if (name.starts_with("NVIDIA "))
        name.remove_prefix(7);
    if (!name.starts_with("GeForce RTX "))
        return false;
    name.remove_prefix(12);
    auto model = name.substr(0, name.find(' '));
    if (model.ends_with("Ti"))
        model.remove_suffix(2);
    else if (model.ends_with('D'))
        model.remove_suffix(1);
    return model.size() == 4 && (model[0] == '3' || model[0] == '4') && model[1] == '0' && model[2] >= '5' &&
           model[2] <= '9' && model[3] == '0';
}

// Only the opt-in frame generator extends the GeForce list to Blackwell.
// This must not change which adapters take the compatibility paths above.
constexpr bool anr_supported(uint32_t vendor, std::string_view name) noexcept {
    if (vendor == 0x1002 || affected(vendor, name)) return true;
    if (vendor != 0x10de) return false;
    if (name.starts_with("NVIDIA ")) name.remove_prefix(7);
    if (!name.starts_with("GeForce RTX 50")) return false;
    name.remove_prefix(14);
    auto suffix = name.substr(0, name.find(' '));
    if (suffix.ends_with("Ti")) suffix.remove_suffix(2);
    else if (suffix.ends_with('D')) suffix.remove_suffix(1);
    return suffix.size() == 2 && suffix[0] >= '1' && suffix[0] <= '9' && suffix[1] == '0';
}

// A limited CPU-visible aperture is not a full BAR. Only use the host twin
// for that case, never in response to an unrelated allocation or driver error.
constexpr bool host_twin(bool compatible, uint64_t bar, uint64_t local, bool cached_coherent, bool placed,
                         bool export_fd) noexcept {
    return compatible && bar >= (128ull << 20) && bar < (1ull << 30) && bar < local && cached_coherent && placed &&
           export_fd;
}

// Host-side compatibility for stock translations. Version only the affected
// pipeline identities, not the global translator or the rest of the prepared store.
inline constexpr uint64_t vehicle_lights = 0xaa1a02e0c797d427ull;
inline constexpr uint64_t wind_boundary = 0x4af797bde23a15a1ull;
inline constexpr uint64_t water_tiles = 0x366cb53ca204ff80ull;
constexpr uint64_t cache_kind(uint64_t hash, uint64_t original, bool enabled) noexcept {
    if (!enabled) return original;
    switch (hash) {
    case vehicle_lights: return 0x4353564f54453031ull;
    case wind_boundary: return 0x424e44564f544531ull;
    case water_tiles: return 0x575452564f544532ull;
    default: return original;
    }
}
constexpr bool has_vote_fix(uint64_t program) noexcept { return cache_kind(program, 0, true) != 0; }

// Require a unique matching loop in a known program. No fixed loop limit,
// shader substitution, dispatch removal, or change to non-vote consumers.
bool simplify_vote(uint64_t program, std::vector<uint32_t>& words);
} // namespace host::gfx::rtx_compat
