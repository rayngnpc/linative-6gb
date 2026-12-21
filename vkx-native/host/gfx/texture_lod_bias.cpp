#include "gfx/texture_lod_bias.h"

#include <algorithm>
#include <charconv>
#include <cmath>

namespace host::gfx {

namespace {

std::string_view trim(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t'))
        s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t'))
        s.remove_suffix(1);
    return s;
}

bool parse_float(std::string_view s, float& out) noexcept {
    s = trim(s);
    if (s.empty())
        return false;
    if (s.front() == '+')
        s.remove_prefix(1);
    const auto [end, err] = std::from_chars(s.data(), s.data() + s.size(), out);
    return err == std::errc{} && end == s.data() + s.size() && std::isfinite(out);
}

} // namespace

TextureLodBiasSetting parse_texture_lod_bias(std::string_view text) noexcept {
    TextureLodBiasSetting s;
    const std::string_view t = trim(text);
    if (t.empty() || t == "off" || t == "0")
        return s;
    if (t == "auto") {
        s.mode = TextureLodBiasSetting::Mode::Auto;
        return s;
    }
    float v = 0.0f;
    if (parse_float(t, v)) {
        s.mode = TextureLodBiasSetting::Mode::Fixed;
        s.value = std::clamp(v, -16.0f, 16.0f);
        return s;
    }
    s.valid = false;
    return s;
}

float resolve_texture_lod_bias(const TextureLodBiasSetting& s, std::string_view upscaler,
                               std::string_view scale_text) noexcept {
    switch (s.mode) {
    case TextureLodBiasSetting::Mode::Off:
        return 0.0f;
    case TextureLodBiasSetting::Mode::Fixed:
        return s.value;
    case TextureLodBiasSetting::Mode::Auto: {
        const std::string_view u = trim(upscaler);
        if (u.empty() || u == "off")
            return 0.0f;
        float scale = 0.0f;
        if (!parse_float(scale_text, scale) || !(scale > 0.0f) || scale >= 1.0f)
            return 0.0f;
        return std::log2(scale);
    }
    }
    return 0.0f;
}

bool texture_lod_bias_applies(const DecodedSamplerState& st) noexcept {
    return !st.compare_enable && st.mip_filter != kSqMipFilterNone && st.min_filter != kSqXyFilterPoint &&
           st.max_lod > st.min_lod;
}

float biased_lod(float title_bias, float add, float max_bias) noexcept {
    const float b = title_bias + add;
    return max_bias > 0.0f ? std::clamp(b, -max_bias, max_bias) : b;
}

} // namespace host::gfx
