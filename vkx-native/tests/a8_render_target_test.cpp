// Issue #4 (the reporter's diagnosis, not yet seen in a capture here): the settings menu draws a mask into an A8_UNORM
// render target and samples its alpha. vkx drew that target in R8_UNORM, so the colour export's .r (or, under an
// alpha-only write mask, nothing) reached the byte the menu then read as alpha, and the list, tabs and description text
// vanished. This checks, without a device, that vkx now draws A8
// render targets in VK_FORMAT_A8_UNORM where the card can, keeps the console's bytes for copies and detiles, and reads
// the result back as the console does; and that a card without A8 attachments keeps the old R8 path.
//
// The attachment model below is Vulkan's (blending.adoc, "Blend Operations" and "Color Write Mask"): an attachment
// format stores the components it has, by name, each from its own blend equation (R, G, B from the colour equation, A
// from the alpha one) where its write mask bit is set. The D3D12 reference is the same rule over DXGI's components.
#include "gfx/desc/pipeline_desc.h"

#include <cmath>
#include <cstdint>
#include <cstdio>

namespace {

using namespace host::gfx;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

// D3D12 enums used below.
constexpr uint32_t kBlendZero = 1, kBlendOne = 2, kBlendSrcAlpha = 5, kBlendInvSrcAlpha = 6, kBlendOpAdd = 1;
constexpr uint8_t kWriteAlpha = 0x8, kWriteAll = 0xF;
constexpr uint32_t kDxgiR8Unorm = 61, kDxgiA8Unorm = 65;

// The NVIDIA RTX 5090 (620.85.02) VK_FORMAT_A8_UNORM optimal-tiling features, as vulkaninfo --show-formats lists them.
constexpr VkFormatFeatureFlags2 kRtx5090A8 =
    VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT |
    VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BLEND_BIT |
    VK_FORMAT_FEATURE_2_BLIT_SRC_BIT | VK_FORMAT_FEATURE_2_BLIT_DST_BIT |
    VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT | VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
    VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT | VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_MINMAX_BIT |
    VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT | VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT |
    VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT;

// One render target of `dxgi` with the given blend; the rest of the PSO is the SDK default a menu pass would use.
GraphicsPipelineDesc menu_pso(uint32_t dxgi, uint8_t write_mask, bool blend) {
    GraphicsPipelineDesc d{};
    d.d3d_rt_formats.num_render_targets = 1;
    d.d3d_rt_formats.rt_formats[0] = dxgi;
    d.d3d_topology_type = 3;
    d.d3d_rasterizer.fill_mode = 3;
    d.d3d_rasterizer.cull_mode = 1;
    d.d3d_rasterizer.depth_clip_enable = 1;
    auto& rt = d.d3d_blend.render_target[0];
    rt.render_target_write_mask = write_mask;
    rt.blend_enable = blend ? 1 : 0;
    rt.src_blend = kBlendSrcAlpha;
    rt.dest_blend = kBlendInvSrcAlpha;
    rt.blend_op = kBlendOpAdd;
    rt.src_blend_alpha = kBlendOne;
    rt.dest_blend_alpha = kBlendInvSrcAlpha;
    rt.blend_op_alpha = kBlendOpAdd;
    map_graphics_pipeline_desc(d, 0);
    return d;
}

float factor(VkBlendFactor f, const float src[4], const float dst[4]) {
    switch (f) {
    case VK_BLEND_FACTOR_ZERO:
        return 0.0f;
    case VK_BLEND_FACTOR_ONE:
        return 1.0f;
    case VK_BLEND_FACTOR_SRC_ALPHA:
        return src[3];
    case VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA:
        return 1.0f - src[3];
    case VK_BLEND_FACTOR_DST_ALPHA:
        return dst[3];
    case VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA:
        return 1.0f - dst[3];
    default:
        std::fprintf(stderr, "factor %d not modelled\n", int(f));
        ++failures;
        return 0.0f;
    }
}

// What an attachment in `format` holds after one fragment writes `src` over `dst` (both logical RGBA, absent
// components reading 0 for colour and 1 for alpha as Vulkan's do), as the logical RGBA the format then holds.
struct Texel {
    float c[4];
};
Texel draw(VkFormat format, const VkPipelineColorBlendAttachmentState& b, const float src[4], Texel dst) {
    const bool has[4] = {format != VK_FORMAT_A8_UNORM, false, false, format == VK_FORMAT_A8_UNORM};
    float d[4] = {has[0] ? dst.c[0] : 0.0f, 0.0f, 0.0f, has[3] ? dst.c[3] : 1.0f};
    const VkColorComponentFlags bit[4] = {VK_COLOR_COMPONENT_R_BIT, VK_COLOR_COMPONENT_G_BIT, VK_COLOR_COMPONENT_B_BIT,
                                          VK_COLOR_COMPONENT_A_BIT};
    Texel out = dst;
    for (int i = 0; i < 4; ++i) {
        if (!has[i] || !(b.colorWriteMask & bit[i]))
            continue;
        float v = src[i];
        if (b.blendEnable) {
            const bool alpha = i == 3;
            const float sf = factor(alpha ? b.srcAlphaBlendFactor : b.srcColorBlendFactor, src, d);
            const float df = factor(alpha ? b.dstAlphaBlendFactor : b.dstColorBlendFactor, src, d);
            v = src[i] * sf + d[i] * df; // VK_BLEND_OP_ADD, the only op these PSOs use
        }
        out.c[i] = std::fmin(1.0f, std::fmax(0.0f, std::round(v * 255.0f) / 255.0f));
    }
    return out;
}

// What a shader sampling the target through vkx's view reads as its .a: the view's swizzle over the format's
// components (absent colour reads 0, absent alpha 1), for an SRV of `srv_dxgi` with the default component mapping.
float sampled_alpha(VkFormat format, uint32_t srv_dxgi, Texel t) {
    const float comp[4] = {format == VK_FORMAT_A8_UNORM ? 0.0f : t.c[0], 0.0f, 0.0f,
                           format == VK_FORMAT_A8_UNORM ? t.c[3] : 1.0f};
    switch (srv_channel_base(srv_dxgi, format)[3]) {
    case VK_COMPONENT_SWIZZLE_IDENTITY:
    case VK_COMPONENT_SWIZZLE_A:
        return comp[3];
    case VK_COMPONENT_SWIZZLE_R:
        return comp[0];
    case VK_COMPONENT_SWIZZLE_ZERO:
        return 0.0f;
    case VK_COMPONENT_SWIZZLE_ONE:
        return 1.0f;
    default:
        std::fprintf(stderr, "alpha swizzle not modelled\n");
        ++failures;
        return -1.0f;
    }
}

bool near(float a, float b) { return std::fabs(a - b) < 1.0f / 255.0f; }

} // namespace

int main() {
    // The format decision: A8 where the card can do all a pooled render target needs, R8 otherwise.
    check(a8_render_target_format(kRtx5090A8) == VK_FORMAT_A8_UNORM, "an RTX 5090 holds A8 render targets in A8");
    check(a8_render_target_format(0) == VK_FORMAT_R8_UNORM, "a card without VK_FORMAT_A8_UNORM keeps R8");
    check(a8_render_target_format(kRtx5090A8 & ~VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BLEND_BIT) ==
              VK_FORMAT_R8_UNORM,
          "no blending into A8: R8");
    check(a8_render_target_format(kRtx5090A8 & ~VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT) == VK_FORMAT_R8_UNORM,
          "no stores to A8 (pooled targets carry unordered access): R8");

    // The pipeline side: the colour attachment format of an A8 target, and that nothing else moved.
    check(map_dxgi_render_target_format(kDxgiA8Unorm) == VK_FORMAT_A8_UNORM, "A8 render targets draw in A8");
    check(map_dxgi_format_strict(kDxgiA8Unorm) == VK_FORMAT_R8_UNORM, "A8 textures stay R8 for sampling and detile");
    for (uint32_t f = 1; f < 200; ++f)
        if (f != kDxgiA8Unorm && map_dxgi_render_target_format(f) != map_dxgi_format_strict(f)) {
            std::fprintf(stderr, "FAIL: DXGI %u render target format moved\n", f);
            ++failures;
        }
    const GraphicsPipelineDesc a8 = menu_pso(kDxgiA8Unorm, kWriteAlpha, true);
    check(a8.vk_color_format_count == 1 && a8.vk_color_formats[0] == VK_FORMAT_A8_UNORM,
          "an A8_UNORM PSO's colour attachment is VK_FORMAT_A8_UNORM");
    check(a8.vk_blend_attachments[0].colorWriteMask == VK_COLOR_COMPONENT_A_BIT,
          "its alpha-only write mask stays on A, the channel A8 has");
    check(a8.vk_blend_attachments[0].srcAlphaBlendFactor == VK_BLEND_FACTOR_ONE &&
              a8.vk_blend_attachments[0].dstAlphaBlendFactor == VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
          "its alpha blend equation is the one A8 uses");
    const GraphicsPipelineDesc r8 = menu_pso(kDxgiR8Unorm, kWriteAll, false);
    check(r8.vk_color_formats[0] == VK_FORMAT_R8_UNORM, "an R8_UNORM PSO stays R8");

    // The image side: an A8 target in A8 keeps the console's bytes (one byte a texel), so raw copies, detiles and
    // re-tiles go ahead; R8 of an A8 texture is its own format; other formats are not A8's.
    check(vk_format_holds_dxgi_bytes(VK_FORMAT_A8_UNORM, kDxgiA8Unorm), "A8 in A8 holds the console's bytes");
    check(vk_format_holds_dxgi_bytes(VK_FORMAT_R8_UNORM, kDxgiA8Unorm), "A8 in R8 holds the console's bytes");
    check(!vk_format_holds_dxgi_bytes(VK_FORMAT_A8_UNORM, kDxgiR8Unorm), "R8 is never held in A8");
    check(!vk_format_holds_dxgi_bytes(VK_FORMAT_R8G8B8A8_UNORM, 85), "a widened B5G6R5 target is still a stand-in");
    check(vk_format_holds_dxgi_bytes(VK_FORMAT_R8G8B8A8_UNORM, 28), "RGBA8 in RGBA8");

    // Sampling: no channel is swizzled twice. A8 in A8 reads as itself; A8 in R8 moves R to A; R8 of an A8 target in A8
    // moves A to R; other formats are untouched.
    {
        const auto id = srv_channel_base(kDxgiA8Unorm, VK_FORMAT_A8_UNORM);
        check(id[0] == VK_COMPONENT_SWIZZLE_R && id[1] == VK_COMPONENT_SWIZZLE_G && id[2] == VK_COMPONENT_SWIZZLE_B &&
                  id[3] == VK_COMPONENT_SWIZZLE_A,
              "an A8 view of an A8 image is not swizzled");
        const auto r = srv_channel_base(kDxgiA8Unorm, VK_FORMAT_R8_UNORM);
        check(r[0] == VK_COMPONENT_SWIZZLE_ZERO && r[3] == VK_COMPONENT_SWIZZLE_R, "an A8 view of R8 reads A from R");
        const auto r_of_a = srv_channel_base(kDxgiR8Unorm, VK_FORMAT_A8_UNORM);
        check(r_of_a[0] == VK_COMPONENT_SWIZZLE_A && r_of_a[1] == VK_COMPONENT_SWIZZLE_ZERO &&
                  r_of_a[3] == VK_COMPONENT_SWIZZLE_ONE,
              "an R8 view of an A8 image reads R from A");
        const auto plain = srv_channel_base(28, VK_FORMAT_R8G8B8A8_UNORM);
        check(plain[0] == VK_COMPONENT_SWIZZLE_R && plain[3] == VK_COMPONENT_SWIZZLE_A, "RGBA8 is not swizzled");
    }

    // The bug: the menu's mask pass draws coverage 0.8 as alpha into a cleared A8 target, with an alpha-only write mask
    // and with every channel enabled (white, as text masks are), then samples the target's alpha. D3D12 and the console
    // keep 0.8 in both cases.
    const float text[4] = {1.0f, 1.0f, 1.0f, 0.8f};
    const Texel cleared{{0.0f, 0.0f, 0.0f, 0.0f}};
    for (uint8_t mask : {kWriteAlpha, kWriteAll}) {
        for (bool blend : {false, true}) {
            const GraphicsPipelineDesc pso = menu_pso(kDxgiA8Unorm, mask, blend);
            const VkPipelineColorBlendAttachmentState& b = pso.vk_blend_attachments[0];
            const float want = 0.8f; // blended: 0.8 * ONE + 0 * INV_SRC_ALPHA over the cleared target

            // Fixed: the target is held as the pipeline draws it, on a card with A8 render targets.
            const VkFormat held = a8_render_target_format(kRtx5090A8);
            const VkFormat drawn = held == VK_FORMAT_A8_UNORM ? pso.vk_color_formats[0] : held;
            const Texel t = draw(drawn, b, text, cleared);
            char what[160];
            std::snprintf(what, sizeof what, "A8 mask (write mask 0x%x, blend %d) samples alpha %.3f, want %.3f",
                          unsigned(mask), int(blend), double(sampled_alpha(drawn, kDxgiA8Unorm, t)), double(want));
            check(near(sampled_alpha(drawn, kDxgiA8Unorm, t), want), what);

            // Before: R8 for both the pipeline and the image. The alpha-only pass wrote nothing (the menu read 0:
            // invisible) and the unblended full one wrote the colour (1.0). Only white blended over black happened to
            // match. A card without A8 render targets still takes this path.
            const Texel old = draw(VK_FORMAT_R8_UNORM, b, text, cleared);
            const float old_alpha = sampled_alpha(VK_FORMAT_R8_UNORM, kDxgiA8Unorm, old);
            if (mask == kWriteAlpha || !blend) {
                std::snprintf(what, sizeof what, "the R8 path is wrong for write mask 0x%x, blend %d (%.3f)",
                              unsigned(mask), int(blend), double(old_alpha));
                check(!near(old_alpha, want), what);
            }
            if (mask == kWriteAlpha)
                check(old_alpha == 0.0f, "the R8 path left an alpha-only mask empty");
        }
    }

    // A clear to (0, 0, 0, 0.5) leaves 0.5 in A8 (Vulkan's clear colour components map by name, as D3D's do).
    {
        VkPipelineColorBlendAttachmentState copy{};
        copy.colorWriteMask = 0xF;
        const float clear[4] = {0.0f, 0.0f, 0.0f, 0.5f};
        const Texel t = draw(VK_FORMAT_A8_UNORM, copy, clear, cleared);
        check(near(sampled_alpha(VK_FORMAT_A8_UNORM, kDxgiA8Unorm, t), 0.5f), "a clear's alpha lands in A8");
    }

    if (failures)
        return 1;
    std::puts("a8_render_target_test: ok");
    return 0;
}
