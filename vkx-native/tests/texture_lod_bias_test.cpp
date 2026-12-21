// texture_lod_bias.h: the switch's parsing, auto's formula, which samplers take the bias, and the clamp.
#include "gfx/texture_lod_bias.h"

#include <cmath>
#include <cstdio>

using namespace host::gfx;

namespace {
int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}
bool near(float a, float b) { return std::fabs(a - b) < 1e-4f; }
} // namespace

int main() {
    using M = TextureLodBiasSetting::Mode;
    expect(parse_texture_lod_bias("").mode == M::Off, "empty is off");
    expect(parse_texture_lod_bias("off").mode == M::Off, "off");
    expect(parse_texture_lod_bias("0").mode == M::Off, "0 is off");
    expect(parse_texture_lod_bias(" auto ").mode == M::Auto, "auto");
    const auto f = parse_texture_lod_bias("-0.585");
    expect(f.mode == M::Fixed && near(f.value, -0.585f), "fixed number");
    expect(parse_texture_lod_bias("+1").mode == M::Fixed, "plus sign");
    expect(near(parse_texture_lod_bias("-99").value, -16.0f), "fixed clamped to -16");
    const auto bad = parse_texture_lod_bias("sharp");
    expect(bad.mode == M::Off && !bad.valid, "bad text is off and invalid");

    TextureLodBiasSetting a;
    a.mode = M::Auto;
    expect(near(resolve_texture_lod_bias(a, "dlss", "0.6666667"), std::log2(0.6666667f)), "auto at 67%");
    expect(near(resolve_texture_lod_bias(a, "dlss", "0.5"), -1.0f), "auto at 50%");
    expect(resolve_texture_lod_bias(a, "dlss", "1") == 0.0f, "auto at 100% adds nothing");
    expect(resolve_texture_lod_bias(a, "off", "0.5") == 0.0f, "auto with no upscaler adds nothing");
    expect(resolve_texture_lod_bias(a, "", "0.5") == 0.0f, "auto with upscaler unset adds nothing");
    expect(resolve_texture_lod_bias(a, "fsr", "x") == 0.0f, "auto with a bad scale adds nothing");
    expect(near(resolve_texture_lod_bias(f, "off", ""), -0.585f), "fixed ignores the upscaler");
    expect(resolve_texture_lod_bias(TextureLodBiasSetting{}, "dlss", "0.5") == 0.0f, "off adds nothing");

    DecodedSamplerState st;
    st.min_filter = kSqXyFilterBilinear;
    st.mip_filter = kSqMipFilterLinear;
    st.min_lod = 0.0f;
    st.max_lod = 12.0f;
    expect(texture_lod_bias_applies(st), "trilinear takes it");
    auto aniso = st;
    aniso.min_filter = kSqXyFilterAnisoBilinear;
    expect(texture_lod_bias_applies(aniso), "anisotropic takes it");
    auto nomip = st;
    nomip.mip_filter = kSqMipFilterNone;
    expect(!texture_lod_bias_applies(nomip), "no mips: not");
    auto point = st;
    point.min_filter = kSqXyFilterPoint;
    expect(!texture_lod_bias_applies(point), "point minification: not");
    auto cmp = st;
    cmp.compare_enable = true;
    expect(!texture_lod_bias_applies(cmp), "depth compare: not");
    auto one = st;
    one.max_lod = 0.0f;
    expect(!texture_lod_bias_applies(one), "a single level: not");

    expect(near(biased_lod(-0.5f, -0.585f, 15.0f), -1.085f), "adds to the title's bias");
    expect(near(biased_lod(-15.0f, -2.0f, 15.0f), -15.0f), "clamped to the device's limit");
    expect(near(biased_lod(-15.0f, -2.0f, 0.0f), -17.0f), "no limit given: not clamped");

    if (failures)
        return 1;
    std::printf("texture_lod_bias_test: ok\n");
    return 0;
}
