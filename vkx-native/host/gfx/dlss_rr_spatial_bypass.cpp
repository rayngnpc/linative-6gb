#include "gfx/dlss_rr_spatial_bypass.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdio>

namespace host::gfx {
namespace {

#include "dlss_rr_spatial_bypass_overrides.inc"

constexpr uint32_t kSpirvMagic = 0x07230203u;

const auto kEntries = [] {
    std::array<DlssRrSpatialBypassEntry, kDlssRrSpatialBypassOverrides.size()> entries{};
    for (size_t i = 0; i < kDlssRrSpatialBypassOverrides.size(); ++i) {
        const auto& src = kDlssRrSpatialBypassOverrides[i];
        entries[i] = {
            src.hash,
            src.name,
            std::span<const uint32_t>(g_dlss_rr_spatial_bypass_overrides_blob + src.spirv_word_offset,
                                      src.spirv_word_count),
            src.description,
        };
    }
    return entries;
}();

bool parse_hex_u32(std::string_view token, uint32_t& out) noexcept {
    if (token.empty())
        return false;
    const char* first = token.data();
    const char* last = token.data() + token.size();
    const auto [ptr, ec] = std::from_chars(first, last, out, 16);
    return ec == std::errc{} && ptr == last;
}

bool parse_dec_u32(std::string_view token, uint32_t& out) noexcept {
    if (token.empty())
        return false;
    const char* first = token.data();
    const char* last = token.data() + token.size();
    const auto [ptr, ec] = std::from_chars(first, last, out, 10);
    return ec == std::errc{} && ptr == last;
}

std::string_view next_token(std::string_view& line) noexcept {
    while (!line.empty() && (line.front() == ' ' || line.front() == '\t' || line.front() == '\r'))
        line.remove_prefix(1);
    size_t n = 0;
    while (n < line.size() && line[n] != ' ' && line[n] != '\t' && line[n] != '\r')
        ++n;
    const std::string_view tok = line.substr(0, n);
    line.remove_prefix(n);
    return tok;
}

} // namespace

std::span<const DlssRrSpatialBypassEntry> all_dlss_rr_spatial_bypasses() noexcept {
    return kEntries;
}

const DlssRrSpatialBypassEntry* find_dlss_rr_spatial_bypass(uint64_t program_hash) noexcept {
    const auto it = std::lower_bound(kEntries.begin(), kEntries.end(), program_hash,
                                     [](const DlssRrSpatialBypassEntry& e, uint64_t key) { return e.hash < key; });
    if (it == kEntries.end() || it->hash != program_hash)
        return nullptr;
    return &*it;
}

bool build_dlss_rr_spatial_bypass_translation(const DlssRrSpatialBypassEntry& entry,
                                              const std::function<uint32_t(const uint32_t[4])>& sampler_index,
                                              ProgramTranslation& out, std::string& why) {
    out = {};
    why.clear();
    if (entry.spirv.size() < 5 || entry.spirv[0] != kSpirvMagic) {
        why = "invalid SPIR-V payload in DLSS-RR spatial bypass table";
        return false;
    }

    bool native_abi = false;
    std::string_view rest = entry.description;
    while (!rest.empty()) {
        const size_t nl = rest.find('\n');
        std::string_view line = (nl == std::string_view::npos) ? rest : rest.substr(0, nl);
        rest = (nl == std::string_view::npos) ? std::string_view{} : rest.substr(nl + 1);
        const std::string_view head = next_token(line);
        if (head.empty() || head[0] == '#')
            continue;
        if (head == "abi") {
            const std::string_view abi = next_token(line);
            if (abi == "native-v1")
                native_abi = true;
            continue;
        }
        if (head == "sampler") {
            uint32_t spec_id = 0;
            uint32_t words[4] = {};
            if (!parse_dec_u32(next_token(line), spec_id) || !parse_hex_u32(next_token(line), words[0]) ||
                !parse_hex_u32(next_token(line), words[1]) || !parse_hex_u32(next_token(line), words[2]) ||
                !parse_hex_u32(next_token(line), words[3])) {
                why = "malformed sampler line in DLSS-RR spatial bypass .desc";
                return false;
            }
            if (!sampler_index) {
                why = "DLSS-RR spatial bypass shader declares a literal sampler without a sampler resolver";
                return false;
            }
            out.specialisation.emplace_back(spec_id, sampler_index(words));
        }
    }

    if (!native_abi) {
        why = "DLSS-RR spatial bypass override is missing `abi native-v1` in its .desc";
        return false;
    }

    out.stage = ProgramStage::Compute;
    out.launch = LaunchLayout::RootRegisters;
    out.native_abi = true;
    out.has_global_store = true;
    out.spirv.assign(entry.spirv.begin(), entry.spirv.end());
    return true;
}

} // namespace host::gfx
