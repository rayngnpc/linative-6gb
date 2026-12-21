#include "gfx/render_sanity_sentinel.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

#include "diag/diag.h"
#include "gfx/vk_backend.h"
#include "os/thread.h"

namespace host::gfx {

namespace {

constexpr uint64_t kBufferSubregionAlign = 256;

uint64_t align_up(uint64_t v, uint64_t align) noexcept {
    return (v + (align - 1u)) & ~(align - 1u);
}

// IEEE-754 binary16 -> binary32 decode (exact NaN/Inf/subnormal preservation).
float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t bits = 0;
    if (exp == 0x1fu) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03ffu;
            bits = sign | (uint32_t(e + 127) << 23) | (m << 13);
        }
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof out);
    return out;
}

// Unsigned 11-bit (5-bit exp, 6-bit mant) or 10-bit (5-bit exp, 5-bit mant) float decode.
float ufloat_to_f32(uint32_t raw, uint32_t mant_bits) noexcept {
    const uint32_t exp = (raw >> mant_bits) & 0x1fu;
    const uint32_t mant = raw & ((1u << mant_bits) - 1u);
    if (exp == 0x1fu)
        return mant ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    if (exp == 0u)
        return std::ldexp(float(mant), -14 - int(mant_bits));
    return std::ldexp(1.0f + float(mant) / float(1u << mant_bits), int(exp) - 15);
}

inline void classify_f32_channel(float v, uint32_t& px_nan, uint32_t& px_inf) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof bits);
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        if ((bits & 0x007fffffu) != 0u)
            ++px_nan;
        else
            ++px_inf;
    }
}

inline void classify_f16_channel(uint16_t h, uint32_t& px_nan, uint32_t& px_inf) noexcept {
    if ((h & 0x7c00u) == 0x7c00u) {
        if ((h & 0x03ffu) != 0u)
            ++px_nan;
        else
            ++px_inf;
    }
}

inline void classify_ufloat_channel(uint32_t raw, uint32_t mant_bits, uint32_t& px_nan, uint32_t& px_inf) noexcept {
    const uint32_t exp = (raw >> mant_bits) & 0x1fu;
    if (exp == 0x1fu) {
        const uint32_t mant = raw & ((1u << mant_bits) - 1u);
        if (mant != 0u)
            ++px_nan;
        else
            ++px_inf;
    }
}

inline bool is_all_magenta_count(uint64_t magenta, uint64_t total) noexcept {
    // 90%+ magenta pixels catches solid magenta and letterboxed/HUD-overlaid magenta frames without false positives.
    return total >= 4u && magenta * 10u >= total * 9u;
}

VkBufferMemoryBarrier2 make_buffer_barrier(VkBuffer buf, VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                                           VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) noexcept {
    VkBufferMemoryBarrier2 b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    b.srcStageMask = src_stage;
    b.srcAccessMask = src_access;
    b.dstStageMask = dst_stage;
    b.dstAccessMask = dst_access;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.buffer = buf;
    b.offset = 0;
    b.size = VK_WHOLE_SIZE;
    return b;
}

VkImageMemoryBarrier2 make_image_general_barrier(VkImage img, VkImageAspectFlags aspects,
                                                 VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                                                 VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) noexcept {
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = src_stage;
    b.srcAccessMask = src_access;
    b.dstStageMask = dst_stage;
    b.dstAccessMask = dst_access;
    b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = {aspects, 0, 1, 0, 1};
    return b;
}

} // namespace

uint32_t sanity_color_format_bpp(VkFormat fmt) noexcept {
    switch (fmt) {
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
        return 4u;
    case VK_FORMAT_R16G16B16A16_SFLOAT:
        return 8u;
    case VK_FORMAT_R32G32B32A32_SFLOAT:
        return 16u;
    default:
        return 0u;
    }
}

uint32_t sanity_depth_format_bpp(VkFormat fmt) noexcept {
    switch (fmt) {
    case VK_FORMAT_D16_UNORM:
    case VK_FORMAT_R16_UNORM:
    case VK_FORMAT_R16_SFLOAT:
        return 2u;
    case VK_FORMAT_D32_SFLOAT:
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
    case VK_FORMAT_D24_UNORM_S8_UINT:
    case VK_FORMAT_X8_D24_UNORM_PACK32:
    case VK_FORMAT_R32_SFLOAT:
        return 4u;
    default:
        return 0u;
    }
}

uint32_t sanity_mv_format_bpp(VkFormat fmt) noexcept {
    switch (fmt) {
    case VK_FORMAT_R16G16_SFLOAT:
        return 4u;
    case VK_FORMAT_R32G32_SFLOAT:
    case VK_FORMAT_R16G16B16A16_SFLOAT:
        return 8u;
    case VK_FORMAT_R32G32B32A32_SFLOAT:
        return 16u;
    default:
        return 0u;
    }
}

bool sanity_format_is_float(VkFormat fmt) noexcept {
    switch (fmt) {
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R32G32B32A32_SFLOAT:
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
    case VK_FORMAT_R16G16_SFLOAT:
    case VK_FORMAT_R32G32_SFLOAT:
    case VK_FORMAT_R16_SFLOAT:
    case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_D32_SFLOAT:
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
        return true;
    default:
        return false;
    }
}

VkImageAspectFlags sanity_depth_copy_aspect(VkFormat fmt) noexcept {
    switch (fmt) {
    case VK_FORMAT_D16_UNORM:
    case VK_FORMAT_D32_SFLOAT:
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
    case VK_FORMAT_D24_UNORM_S8_UINT:
    case VK_FORMAT_X8_D24_UNORM_PACK32:
        return VK_IMAGE_ASPECT_DEPTH_BIT;
    default:
        return VK_IMAGE_ASPECT_COLOR_BIT;
    }
}

ColorSanityReport analyze_color_sanity(VkFormat fmt, uint32_t width, uint32_t height, const void* pixels,
                                       size_t bytes) noexcept {
    ColorSanityReport rep{};
    const uint32_t bpp = sanity_color_format_bpp(fmt);
    if (!pixels || !width || !height || !bpp)
        return rep;
    const uint64_t total_px = uint64_t(width) * uint64_t(height);
    const uint64_t avail_px = uint64_t(bytes) / uint64_t(bpp);
    const uint64_t n = std::min(total_px, avail_px);
    if (n == 0)
        return rep;

    rep.pixels_checked = n;
    const auto* p = static_cast<const uint8_t*>(pixels);

    const bool is_bgra8 = (fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_SRGB);
    const bool is_rgba8 = (fmt == VK_FORMAT_R8G8B8A8_UNORM || fmt == VK_FORMAT_R8G8B8A8_SRGB ||
                           fmt == VK_FORMAT_A8B8G8R8_UNORM_PACK32 || fmt == VK_FORMAT_A8B8G8R8_SRGB_PACK32);

    if (is_rgba8 || is_bgra8) {
        const size_t r_off = is_bgra8 ? 2 : 0;
        const size_t b_off = is_bgra8 ? 0 : 2;
        uint8_t min_r = 255, max_r = 0;
        uint8_t min_g = 255, max_g = 0;
        uint8_t min_b = 255, max_b = 0;
        uint64_t magenta = 0;
        for (uint64_t i = 0; i < n; ++i) {
            const uint8_t* px = p + i * 4u;
            const uint8_t r = px[r_off];
            const uint8_t g = px[1];
            const uint8_t b = px[b_off];
            min_r = std::min(min_r, r);
            max_r = std::max(max_r, r);
            min_g = std::min(min_g, g);
            max_g = std::max(max_g, g);
            min_b = std::min(min_b, b);
            max_b = std::max(max_b, b);
            // R > 0.9 (~230/255), G < 0.05 (~12/255), B > 0.9 (~230/255).
            if (r >= 230u && g <= 12u && b >= 230u)
                ++magenta;
        }
        rep.magenta_pixels = magenta;
        rep.first_rgb[0] = float(p[r_off]) / 255.0f;
        rep.first_rgb[1] = float(p[1]) / 255.0f;
        rep.first_rgb[2] = float(p[b_off]) / 255.0f;
        rep.all_magenta = is_all_magenta_count(magenta, n);
        if (n >= 4u && min_r == max_r && min_g == max_g && min_b == max_b) {
            rep.constant_frame = true;
            rep.all_black = (min_r == 0u && min_g == 0u && min_b == 0u);
        }
        return rep;
    }

    if (fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32 || fmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32) {
        const bool swap_rb = (fmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32);
        uint32_t min_r = 1023, max_r = 0;
        uint32_t min_g = 1023, max_g = 0;
        uint32_t min_b = 1023, max_b = 0;
        uint64_t magenta = 0;
        for (uint64_t i = 0; i < n; ++i) {
            uint32_t w = 0;
            std::memcpy(&w, p + i * 4u, 4);
            const uint32_t c0 = w & 0x3ffu;
            const uint32_t g = (w >> 10) & 0x3ffu;
            const uint32_t c2 = (w >> 20) & 0x3ffu;
            const uint32_t r = swap_rb ? c2 : c0;
            const uint32_t b = swap_rb ? c0 : c2;
            if (i == 0) {
                rep.first_rgb[0] = float(r) / 1023.0f;
                rep.first_rgb[1] = float(g) / 1023.0f;
                rep.first_rgb[2] = float(b) / 1023.0f;
            }
            min_r = std::min(min_r, r);
            max_r = std::max(max_r, r);
            min_g = std::min(min_g, g);
            max_g = std::max(max_g, g);
            min_b = std::min(min_b, b);
            max_b = std::max(max_b, b);
            // R > 0.9 (~921/1023), G < 0.05 (~51/1023), B > 0.9 (~921/1023).
            if (r >= 921u && g <= 51u && b >= 921u)
                ++magenta;
        }
        rep.magenta_pixels = magenta;
        rep.all_magenta = is_all_magenta_count(magenta, n);
        if (n >= 4u && min_r == max_r && min_g == max_g && min_b == max_b) {
            rep.constant_frame = true;
            rep.all_black = (min_r == 0u && min_g == 0u && min_b == 0u);
        }
        return rep;
    }

    float min_r = std::numeric_limits<float>::infinity();
    float max_r = -std::numeric_limits<float>::infinity();
    float min_g = std::numeric_limits<float>::infinity();
    float max_g = -std::numeric_limits<float>::infinity();
    float min_b = std::numeric_limits<float>::infinity();
    float max_b = -std::numeric_limits<float>::infinity();
    float peak_hdr = -std::numeric_limits<float>::infinity();
    uint64_t finite_px = 0;

    for (uint64_t i = 0; i < n; ++i) {
        uint32_t px_nan = 0;
        uint32_t px_inf = 0;
        float r = 0.0f, g = 0.0f, b = 0.0f;

        if (fmt == VK_FORMAT_R16G16B16A16_SFLOAT) {
            uint16_t h[4]{};
            std::memcpy(h, p + i * 8u, 8);
            classify_f16_channel(h[0], px_nan, px_inf);
            classify_f16_channel(h[1], px_nan, px_inf);
            classify_f16_channel(h[2], px_nan, px_inf);
            classify_f16_channel(h[3], px_nan, px_inf);
            if (px_nan == 0 && px_inf == 0) {
                r = f16_to_f32(h[0]);
                g = f16_to_f32(h[1]);
                b = f16_to_f32(h[2]);
            }
        } else if (fmt == VK_FORMAT_R32G32B32A32_SFLOAT) {
            float f[4]{};
            std::memcpy(f, p + i * 16u, 16);
            classify_f32_channel(f[0], px_nan, px_inf);
            classify_f32_channel(f[1], px_nan, px_inf);
            classify_f32_channel(f[2], px_nan, px_inf);
            classify_f32_channel(f[3], px_nan, px_inf);
            if (px_nan == 0 && px_inf == 0) {
                r = f[0];
                g = f[1];
                b = f[2];
            }
        } else if (fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32) {
            uint32_t w = 0;
            std::memcpy(&w, p + i * 4u, 4);
            const uint32_t rr = w & 0x7ffu;
            const uint32_t gg = (w >> 11) & 0x7ffu;
            const uint32_t bb = (w >> 22) & 0x3ffu;
            classify_ufloat_channel(rr, 6u, px_nan, px_inf);
            classify_ufloat_channel(gg, 6u, px_nan, px_inf);
            classify_ufloat_channel(bb, 5u, px_nan, px_inf);
            if (px_nan == 0 && px_inf == 0) {
                r = ufloat_to_f32(rr, 6u);
                g = ufloat_to_f32(gg, 6u);
                b = ufloat_to_f32(bb, 5u);
            }
        }

        if (px_nan != 0 || px_inf != 0) {
            rep.nan_channels += px_nan;
            rep.inf_channels += px_inf;
            if (px_nan != 0)
                ++rep.nan_pixels;
            if (px_inf != 0)
                ++rep.inf_pixels;
            ++rep.nan_inf_pixels;
            continue;
        }

        if (finite_px == 0) {
            rep.first_rgb[0] = r;
            rep.first_rgb[1] = g;
            rep.first_rgb[2] = b;
        }
        ++finite_px;
        min_r = std::min(min_r, r);
        max_r = std::max(max_r, r);
        min_g = std::min(min_g, g);
        max_g = std::max(max_g, g);
        min_b = std::min(min_b, b);
        max_b = std::max(max_b, b);
        if (r > 0.9f && g >= -0.05f && g < 0.05f && b > 0.9f)
            ++rep.magenta_pixels;
        const float mx = std::max({r, g, b});
        if (mx > peak_hdr) {
            peak_hdr = mx;
            rep.peak_hdr_rgb[0] = r;
            rep.peak_hdr_rgb[1] = g;
            rep.peak_hdr_rgb[2] = b;
        }
        if ((r > 5.0f && r > 3.0f * std::max({g, b, 0.01f})) || (g > 5.0f && g > 3.0f * std::max({r, b, 0.01f})) ||
            (b > 5.0f && b > 3.0f * std::max({r, g, 0.01f})))
            ++rep.chroma_spike_pixels;
        if (mx >= 60000.0f)
            ++rep.fp16_sat_pixels;
    }

    rep.all_magenta = is_all_magenta_count(rep.magenta_pixels, n);
    if (n >= 4u && finite_px == n && (max_r - min_r) <= 1e-4f && (max_g - min_g) <= 1e-4f && (max_b - min_b) <= 1e-4f) {
        rep.constant_frame = true;
        rep.all_black = (std::fabs(min_r) <= 1e-4f && std::fabs(min_g) <= 1e-4f && std::fabs(min_b) <= 1e-4f);
    }
    return rep;
}

DepthSanityReport analyze_depth_sanity(VkFormat fmt, uint32_t width, uint32_t height, const void* pixels,
                                       size_t bytes) noexcept {
    DepthSanityReport rep{};
    const uint32_t bpp = sanity_depth_format_bpp(fmt);
    if (!pixels || !width || !height || !bpp)
        return rep;
    const uint64_t total_px = uint64_t(width) * uint64_t(height);
    const uint64_t avail_px = uint64_t(bytes) / uint64_t(bpp);
    const uint64_t n = std::min(total_px, avail_px);
    if (n == 0)
        return rep;

    rep.pixels_checked = n;
    const auto* p = static_cast<const uint8_t*>(pixels);

    float min_d = std::numeric_limits<float>::infinity();
    float max_d = -std::numeric_limits<float>::infinity();
    uint64_t finite_px = 0;

    if (fmt == VK_FORMAT_D32_SFLOAT || fmt == VK_FORMAT_D32_SFLOAT_S8_UINT || fmt == VK_FORMAT_R32_SFLOAT) {
        for (uint64_t i = 0; i < n; ++i) {
            float d = 0.0f;
            std::memcpy(&d, p + i * 4u, 4);
            uint32_t px_nan = 0, px_inf = 0;
            classify_f32_channel(d, px_nan, px_inf);
            if (px_nan != 0 || px_inf != 0) {
                if (px_nan != 0)
                    ++rep.nan_pixels;
                if (px_inf != 0)
                    ++rep.inf_pixels;
                ++rep.nan_inf_pixels;
                continue;
            }
            ++finite_px;
            min_d = std::min(min_d, d);
            max_d = std::max(max_d, d);
        }
    } else if (fmt == VK_FORMAT_R16_SFLOAT) {
        for (uint64_t i = 0; i < n; ++i) {
            uint16_t h = 0;
            std::memcpy(&h, p + i * 2u, 2);
            uint32_t px_nan = 0, px_inf = 0;
            classify_f16_channel(h, px_nan, px_inf);
            if (px_nan != 0 || px_inf != 0) {
                if (px_nan != 0)
                    ++rep.nan_pixels;
                if (px_inf != 0)
                    ++rep.inf_pixels;
                ++rep.nan_inf_pixels;
                continue;
            }
            const float d = f16_to_f32(h);
            ++finite_px;
            min_d = std::min(min_d, d);
            max_d = std::max(max_d, d);
        }
    } else if (fmt == VK_FORMAT_D16_UNORM || fmt == VK_FORMAT_R16_UNORM) {
        uint16_t min_u = 65535u, max_u = 0u;
        for (uint64_t i = 0; i < n; ++i) {
            uint16_t u = 0;
            std::memcpy(&u, p + i * 2u, 2);
            min_u = std::min(min_u, u);
            max_u = std::max(max_u, u);
        }
        finite_px = n;
        min_d = float(min_u) / 65535.0f;
        max_d = float(max_u) / 65535.0f;
    } else if (fmt == VK_FORMAT_D24_UNORM_S8_UINT || fmt == VK_FORMAT_X8_D24_UNORM_PACK32) {
        uint32_t min_u = 0x00ffffffu, max_u = 0u;
        for (uint64_t i = 0; i < n; ++i) {
            uint32_t w = 0;
            std::memcpy(&w, p + i * 4u, 4);
            const uint32_t u = w & 0x00ffffffu;
            min_u = std::min(min_u, u);
            max_u = std::max(max_u, u);
        }
        finite_px = n;
        min_d = float(min_u) / 16777215.0f;
        max_d = float(max_u) / 16777215.0f;
    }

    if (finite_px > 0) {
        rep.min_depth = min_d;
        rep.max_depth = max_d;
    }
    rep.flat_depth = (n >= 4u && finite_px == n && min_d == max_d);
    return rep;
}

MvSanityReport analyze_mv_sanity(VkFormat fmt, uint32_t width, uint32_t height, const void* pixels, size_t bytes,
                                 float mv_scale_x, float mv_scale_y) noexcept {
    MvSanityReport rep{};
    const uint32_t bpp = sanity_mv_format_bpp(fmt);
    if (!pixels || !width || !height || !bpp)
        return rep;
    const uint64_t total_px = uint64_t(width) * uint64_t(height);
    const uint64_t avail_px = uint64_t(bytes) / uint64_t(bpp);
    const uint64_t n = std::min(total_px, avail_px);
    if (n == 0)
        return rep;

    rep.pixels_checked = n;
    const double sx = (std::isfinite(mv_scale_x) && mv_scale_x != 0.0f) ? std::fabs(double(mv_scale_x)) : 1.0;
    const double sy = (std::isfinite(mv_scale_y) && mv_scale_y != 0.0f) ? std::fabs(double(mv_scale_y)) : 1.0;
    const double limit = 2.0 * double(std::max(width, height));
    const double limit_sq = limit * limit;
    rep.threshold = float(limit);

    const auto* p = static_cast<const uint8_t*>(pixels);
    double max_sq = 0.0;

    for (uint64_t i = 0; i < n; ++i) {
        uint32_t px_nan = 0;
        uint32_t px_inf = 0;
        float vx = 0.0f, vy = 0.0f;

        if (fmt == VK_FORMAT_R16G16_SFLOAT || fmt == VK_FORMAT_R16G16B16A16_SFLOAT) {
            uint16_t h[2]{};
            std::memcpy(h, p + i * bpp, 4);
            classify_f16_channel(h[0], px_nan, px_inf);
            classify_f16_channel(h[1], px_nan, px_inf);
            if (px_nan == 0 && px_inf == 0) {
                vx = f16_to_f32(h[0]);
                vy = f16_to_f32(h[1]);
            }
        } else if (fmt == VK_FORMAT_R32G32_SFLOAT || fmt == VK_FORMAT_R32G32B32A32_SFLOAT) {
            float f[2]{};
            std::memcpy(f, p + i * bpp, 8);
            classify_f32_channel(f[0], px_nan, px_inf);
            classify_f32_channel(f[1], px_nan, px_inf);
            if (px_nan == 0 && px_inf == 0) {
                vx = f[0];
                vy = f[1];
            }
        }

        if (px_nan != 0 || px_inf != 0) {
            rep.nan_channels += px_nan;
            rep.inf_channels += px_inf;
            if (px_nan != 0)
                ++rep.nan_pixels;
            if (px_inf != 0)
                ++rep.inf_pixels;
            ++rep.nan_inf_pixels;
            continue;
        }

        const double dx = std::fabs(double(vx)) * sx;
        const double dy = std::fabs(double(vy)) * sy;
        const double mag_sq = dx * dx + dy * dy;
        if (mag_sq > max_sq)
            max_sq = mag_sq;
        if (dx > limit || dy > limit || mag_sq > limit_sq)
            ++rep.exploding_pixels;
    }

    rep.max_abs_mv = float(std::sqrt(max_sq));
    rep.exploding_mv = (rep.exploding_pixels > 0);
    return rep;
}

RenderSanitySentinel::~RenderSanitySentinel() {
    shutdown();
}

void RenderSanitySentinel::configure(VkDeviceContext* ctx, bool enabled, uint64_t warmup_presents,
                                     uint64_t interval_presents) noexcept {
    ctx_ = ctx;
    owner_pid_ = os::process_id();
    warmup_presents_.store(warmup_presents, std::memory_order_relaxed);
    interval_presents_.store(std::max<uint64_t>(1u, interval_presents), std::memory_order_relaxed);
    dlss_eval_count_.store(0, std::memory_order_relaxed);
    enabled_.store(enabled && ctx != nullptr, std::memory_order_release);
}

void RenderSanitySentinel::configure_for_test(bool enabled, uint64_t warmup_presents, uint64_t interval_presents,
                                              bool reset_stats) noexcept {
    warmup_presents_.store(warmup_presents, std::memory_order_relaxed);
    interval_presents_.store(std::max<uint64_t>(1u, interval_presents), std::memory_order_relaxed);
    dlss_eval_count_.store(0, std::memory_order_relaxed);
    if (reset_stats)
        reset_stats_for_test();
    enabled_.store(enabled && ctx_ != nullptr, std::memory_order_release);
}

void RenderSanitySentinel::reset_stats_for_test() noexcept {
    dlss_eval_count_.store(0, std::memory_order_relaxed);
    color_checks_.store(0, std::memory_order_relaxed);
    dlss_checks_.store(0, std::memory_order_relaxed);
    nan_inf_events_.store(0, std::memory_order_relaxed);
    nan_pixels_total_.store(0, std::memory_order_relaxed);
    inf_pixels_total_.store(0, std::memory_order_relaxed);
    nan_channels_total_.store(0, std::memory_order_relaxed);
    inf_channels_total_.store(0, std::memory_order_relaxed);
    constant_frame_warnings_.store(0, std::memory_order_relaxed);
    all_magenta_warnings_.store(0, std::memory_order_relaxed);
    hdr_chroma_spike_warnings_.store(0, std::memory_order_relaxed);
    hdr_fp16_sat_warnings_.store(0, std::memory_order_relaxed);
    flat_depth_warnings_.store(0, std::memory_order_relaxed);
    exploding_mv_warnings_.store(0, std::memory_order_relaxed);
}

bool RenderSanitySentinel::should_check_frame(uint64_t frame) const noexcept {
    if (!enabled())
        return false;
    const uint64_t warmup = warmup_presents_.load(std::memory_order_relaxed);
    const uint64_t interval = std::max<uint64_t>(1u, interval_presents_.load(std::memory_order_relaxed));
    if (frame < warmup)
        return false;
    return ((frame - warmup) % interval) == 0;
}

bool RenderSanitySentinel::ensure_staging_buffer(StagingBuffer& sb, uint64_t bytes) {
    if (!ctx_ || !ctx_->device() || bytes == 0)
        return false;
    if (sb.buffer != VK_NULL_HANDLE && sb.capacity >= bytes)
        return true;
    free_staging_buffer(sb);

    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (vkCreateBuffer(ctx_->device(), &bci, nullptr, &sb.buffer) != VK_SUCCESS) {
        sb.buffer = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(ctx_->device(), sb.buffer, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = ctx_->find_memory_type_public(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                                                               VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (ai.memoryTypeIndex == UINT32_MAX) {
        ai.memoryTypeIndex = ctx_->find_memory_type_public(
            req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }
    if (ai.memoryTypeIndex == UINT32_MAX ||
        ctx_->gpu_memory().card().allocate(memory::MemClass::Internal, ai, &sb.memory) != VK_SUCCESS) {
        vkDestroyBuffer(ctx_->device(), sb.buffer, nullptr);
        sb.buffer = VK_NULL_HANDLE;
        sb.memory = VK_NULL_HANDLE;
        return false;
    }
    if (vkBindBufferMemory(ctx_->device(), sb.buffer, sb.memory, 0) != VK_SUCCESS ||
        vkMapMemory(ctx_->device(), sb.memory, 0, bytes, 0, &sb.map) != VK_SUCCESS) {
        ctx_->gpu_memory().card().free(sb.memory);
        vkDestroyBuffer(ctx_->device(), sb.buffer, nullptr);
        sb.buffer = VK_NULL_HANDLE;
        sb.memory = VK_NULL_HANDLE;
        sb.map = nullptr;
        return false;
    }
    sb.capacity = bytes;
    allocated_staging_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    return true;
}

void RenderSanitySentinel::free_staging_buffer(StagingBuffer& sb) noexcept {
    if (ctx_ && ctx_->device()) {
        if (sb.map)
            vkUnmapMemory(ctx_->device(), sb.memory);
        if (sb.buffer != VK_NULL_HANDLE)
            vkDestroyBuffer(ctx_->device(), sb.buffer, nullptr);
        if (sb.memory != VK_NULL_HANDLE)
            ctx_->gpu_memory().card().free(sb.memory);
    }
    if (sb.capacity != 0)
        allocated_staging_bytes_.fetch_sub(sb.capacity, std::memory_order_relaxed);
    sb.buffer = VK_NULL_HANDLE;
    sb.memory = VK_NULL_HANDLE;
    sb.map = nullptr;
    sb.capacity = 0;
}

void RenderSanitySentinel::enqueue_job_locked(Job job) {
    if (stopping_ || os::process_id() != owner_pid_) {
        if (job.kind == Job::Kind::Color) {
            color_slots_[job.slot].in_use = false;
        } else {
            DlssSlot& s = dlss_slots_[job.slot];
            s.pending_analysis = false;
            s.analyzed = true;
            if (!s.recording_alive)
                s.in_use = false;
        }
        return;
    }
    if (!worker_.joinable())
        worker_ = std::thread([this] { worker_loop(); });
    queue_.push_back(job);
    cv_.notify_one();
}

uint32_t RenderSanitySentinel::try_record_present_color(VkCommandBuffer cmd, uint64_t present_frame, const Image* src,
                                                        int32_t src_x0, int32_t src_y0, int32_t src_x1, int32_t src_y1,
                                                        bool emit_src_barrier) {
    if (!should_check_frame(present_frame))
        return UINT32_MAX;
    if (!ctx_ || cmd == VK_NULL_HANDLE || !src || src->image == VK_NULL_HANDLE || src->samples != 1u ||
        (src->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) == 0 || (src->aspects & VK_IMAGE_ASPECT_COLOR_BIT) == 0) {
        return UINT32_MAX;
    }
    const uint32_t bpp = sanity_color_format_bpp(src->format);
    if (bpp == 0 || src->width == 0 || src->height == 0)
        return UINT32_MAX;

    int32_t x0 = std::clamp<int32_t>(src_x0, 0, int32_t(src->width));
    int32_t y0 = std::clamp<int32_t>(src_y0, 0, int32_t(src->height));
    int32_t x1 = std::clamp<int32_t>(src_x1, x0, int32_t(src->width));
    int32_t y1 = std::clamp<int32_t>(src_y1, y0, int32_t(src->height));
    if (x1 <= x0 || y1 <= y0) {
        x0 = 0;
        y0 = 0;
        x1 = int32_t(src->width);
        y1 = int32_t(src->height);
    }
    const uint32_t copy_w = uint32_t(x1 - x0);
    const uint32_t copy_h = uint32_t(y1 - y0);
    const uint64_t bytes = uint64_t(copy_w) * uint64_t(copy_h) * uint64_t(bpp);
    if (bytes == 0)
        return UINT32_MAX;

    uint32_t slot_idx = UINT32_MAX;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stopping_)
            return UINT32_MAX;
        for (uint32_t i = 0; i < kColorSlots; ++i) {
            if (!color_slots_[i].in_use) {
                color_slots_[i].in_use = true;
                slot_idx = i;
                break;
            }
        }
    }
    if (slot_idx == UINT32_MAX)
        return UINT32_MAX;

    ColorSlot& slot = color_slots_[slot_idx];
    if (!ensure_staging_buffer(slot.buf, bytes)) {
        cancel_color_slot(slot_idx);
        return UINT32_MAX;
    }
    slot.frame = present_frame;
    slot.format = src->format;
    slot.width = copy_w;
    slot.height = copy_h;
    slot.bytes = bytes;

    VkBufferMemoryBarrier2 pre_buf =
        make_buffer_barrier(slot.buf.buffer, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT,
                            VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkImageMemoryBarrier2 pre_img{};
    VkDependencyInfo pre_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    pre_dep.bufferMemoryBarrierCount = 1;
    pre_dep.pBufferMemoryBarriers = &pre_buf;
    if (emit_src_barrier) {
        pre_img = make_image_general_barrier(src->image, src->aspects, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                             VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
                                             VK_ACCESS_2_TRANSFER_READ_BIT);
        pre_dep.imageMemoryBarrierCount = 1;
        pre_dep.pImageMemoryBarriers = &pre_img;
    }
    vkCmdPipelineBarrier2(cmd, &pre_dep);

    VkBufferImageCopy region{};
    region.bufferOffset = 0;
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageOffset = {x0, y0, 0};
    region.imageExtent = {copy_w, copy_h, 1};
    vkCmdCopyImageToBuffer(cmd, src->image, VK_IMAGE_LAYOUT_GENERAL, slot.buf.buffer, 1, &region);

    VkBufferMemoryBarrier2 post_buf =
        make_buffer_barrier(slot.buf.buffer, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
    VkDependencyInfo post_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    post_dep.bufferMemoryBarrierCount = 1;
    post_dep.pBufferMemoryBarriers = &post_buf;
    vkCmdPipelineBarrier2(cmd, &post_dep);

    return slot_idx;
}

void RenderSanitySentinel::on_color_copy_completed(uint32_t slot_idx) {
    if (slot_idx >= kColorSlots)
        return;
    std::lock_guard<std::mutex> lk(mu_);
    enqueue_job_locked({Job::Kind::Color, slot_idx});
}

void RenderSanitySentinel::cancel_color_slot(uint32_t slot_idx) noexcept {
    if (slot_idx >= kColorSlots)
        return;
    std::lock_guard<std::mutex> lk(mu_);
    color_slots_[slot_idx].in_use = false;
}

uint32_t RenderSanitySentinel::try_record_dlss_inputs(VkCommandBuffer cmd, uint64_t present_frame,
                                                      const DlssEvaluateDesc& op) {
    if (!enabled())
        return UINT32_MAX;
    const uint64_t eval_idx = dlss_eval_count_.fetch_add(1, std::memory_order_relaxed) + 1;
    if (!should_check_frame(eval_idx))
        return UINT32_MAX;
    return record_dlss_copies(cmd, present_frame, op, nullptr, false, nullptr);
}

void RenderSanitySentinel::arm_dlss_input_dump(const std::string& dir) noexcept {
    if (dir.empty())
        return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        dump_dir_ = dir;
        ++dump_pair_id_;
    }
    dump_remaining_.store(kDumpFrames, std::memory_order_release);
}

uint32_t RenderSanitySentinel::try_record_dlss_input_dump(VkCommandBuffer cmd, uint64_t present_frame,
                                                          const DlssEvaluateDesc& op, bool rr) {
    uint32_t left = dump_remaining_.load(std::memory_order_acquire);
    do {
        if (left == 0)
            return UINT32_MAX;
    } while (!dump_remaining_.compare_exchange_weak(left, left - 1, std::memory_order_acq_rel));
    const uint32_t pair_index = kDumpFrames - left; // 0 = first of the pair
    std::string dir;
    dlss_dump::Meta pair;
    {
        std::lock_guard<std::mutex> lk(mu_);
        dir = dump_dir_;
        if (pair_index == 0)
            dump_pair_first_ = present_frame;
        pair.pair_id = dump_pair_id_;
        pair.pair_first_frame = dump_pair_first_;
        pair.pair_index = pair_index;
    }
    const uint32_t slot = record_dlss_copies(cmd, present_frame, op, &dir, rr, &pair);
    if (slot == UINT32_MAX) {
        if (pair_index == 0) // no point in a lone second frame
            dump_remaining_.store(0, std::memory_order_release);
        auto why = [](const Image* img, uint32_t bpp) -> const char* {
            if (!img || img->image == VK_NULL_HANDLE)
                return "none";
            if (!bpp)
                return "format";
            if (img->samples != 1u)
                return "multisampled";
            if ((img->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) == 0)
                return "no_transfer_src";
            return "ok";
        };
        DIAG_ALWAYS(gfx_capture_burst,
                    "what=dlss_inputs written=0 frame=%llu pair=%llu pair_index=%u color=%s depth=%s mv=%s (no "
                    "staging slot or nothing copyable)",
                    static_cast<unsigned long long>(present_frame), static_cast<unsigned long long>(pair.pair_id),
                    pair_index,
                    why(op.color, op.color ? sanity_color_format_bpp(op.color->format) : 0u),
                    why(op.depth, op.depth ? sanity_depth_format_bpp(op.depth->format) : 0u),
                    why(op.motion_vectors, op.motion_vectors ? sanity_mv_format_bpp(op.motion_vectors->format) : 0u));
    }
    return slot;
}

uint32_t RenderSanitySentinel::record_dlss_copies(VkCommandBuffer cmd, uint64_t present_frame,
                                                  const DlssEvaluateDesc& op, const std::string* dump_dir, bool rr,
                                                  const dlss_dump::Meta* pair) {
    if (!ctx_ || cmd == VK_NULL_HANDLE)
        return UINT32_MAX;

    auto can_copy = [](const Image* img, uint32_t bpp, VkImageAspectFlags copy_aspect) noexcept {
        return img && img->image != VK_NULL_HANDLE && img->samples == 1u && img->width > 0 && img->height > 0 &&
               bpp > 0 && (img->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0 && (img->aspects & copy_aspect) != 0;
    };

    const uint32_t c_bpp = op.color ? sanity_color_format_bpp(op.color->format) : 0u;
    const bool do_color = can_copy(op.color, c_bpp, VK_IMAGE_ASPECT_COLOR_BIT);

    const VkImageAspectFlags d_aspect = op.depth ? sanity_depth_copy_aspect(op.depth->format) : 0u;
    const uint32_t d_bpp = op.depth ? sanity_depth_format_bpp(op.depth->format) : 0u;
    const bool do_depth = can_copy(op.depth, d_bpp, d_aspect);

    const uint32_t m_bpp = op.motion_vectors ? sanity_mv_format_bpp(op.motion_vectors->format) : 0u;
    const bool do_mv = can_copy(op.motion_vectors, m_bpp, VK_IMAGE_ASPECT_COLOR_BIT);

    if (!do_color && !do_depth && !do_mv)
        return UINT32_MAX;

    uint64_t cursor = 0;
    uint64_t c_off = 0, c_bytes = 0, d_off = 0, d_bytes = 0, m_off = 0, m_bytes = 0;
    uint32_t c_w = 0, c_h = 0, d_w = 0, d_h = 0, m_w = 0, m_h = 0;

    if (do_color) {
        c_w = (op.render_width && op.render_width <= op.color->width) ? op.render_width : op.color->width;
        c_h = (op.render_height && op.render_height <= op.color->height) ? op.render_height : op.color->height;
        c_off = cursor;
        c_bytes = uint64_t(c_w) * uint64_t(c_h) * uint64_t(c_bpp);
        cursor = align_up(c_off + c_bytes, kBufferSubregionAlign);
    }
    if (do_depth) {
        d_w = (op.render_width && op.render_width <= op.depth->width) ? op.render_width : op.depth->width;
        d_h = (op.render_height && op.render_height <= op.depth->height) ? op.render_height : op.depth->height;
        d_off = cursor;
        d_bytes = uint64_t(d_w) * uint64_t(d_h) * uint64_t(d_bpp);
        cursor = align_up(d_off + d_bytes, kBufferSubregionAlign);
    }
    if (do_mv) {
        m_w = (op.low_res_mv && op.render_width && op.render_width <= op.motion_vectors->width)
                  ? op.render_width
                  : op.motion_vectors->width;
        m_h = (op.low_res_mv && op.render_height && op.render_height <= op.motion_vectors->height)
                  ? op.render_height
                  : op.motion_vectors->height;
        m_off = cursor;
        m_bytes = uint64_t(m_w) * uint64_t(m_h) * uint64_t(m_bpp);
        cursor = align_up(m_off + m_bytes, kBufferSubregionAlign);
    }
    if (cursor == 0)
        return UINT32_MAX;

    uint32_t slot_idx = UINT32_MAX;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stopping_)
            return UINT32_MAX;
        for (uint32_t i = 0; i < kDlssSlots; ++i) {
            if (!dlss_slots_[i].in_use) {
                DlssSlot& s = dlss_slots_[i];
                s.in_use = true;
                s.recording_alive = true;
                s.analyzed = false;
                s.pending_analysis = false;
                slot_idx = i;
                break;
            }
        }
    }
    if (slot_idx == UINT32_MAX)
        return UINT32_MAX;

    DlssSlot& slot = dlss_slots_[slot_idx];
    if (!ensure_staging_buffer(slot.buf, cursor)) {
        release_dlss_recording(slot_idx);
        return UINT32_MAX;
    }

    slot.frame = present_frame;
    slot.has_color = do_color;
    slot.color_offset = c_off;
    slot.color_bytes = c_bytes;
    slot.color_fmt = do_color ? op.color->format : VK_FORMAT_UNDEFINED;
    slot.color_w = c_w;
    slot.color_h = c_h;

    slot.has_depth = do_depth;
    slot.depth_offset = d_off;
    slot.depth_bytes = d_bytes;
    slot.depth_fmt = do_depth ? op.depth->format : VK_FORMAT_UNDEFINED;
    slot.depth_w = d_w;
    slot.depth_h = d_h;

    slot.has_mv = do_mv;
    slot.mv_offset = m_off;
    slot.mv_bytes = m_bytes;
    slot.mv_fmt = do_mv ? op.motion_vectors->format : VK_FORMAT_UNDEFINED;
    slot.mv_w = m_w;
    slot.mv_h = m_h;
    slot.mv_scale_x = op.mv_scale_x;
    slot.mv_scale_y = op.mv_scale_y;

    slot.dump = dump_dir != nullptr;
    slot.dump_dir = dump_dir ? *dump_dir : std::string();
    slot.color_bpp = do_color ? c_bpp : 0u;
    slot.depth_bpp = do_depth ? d_bpp : 0u;
    slot.mv_bpp = do_mv ? m_bpp : 0u;
    if (dump_dir) {
        dlss_dump::Meta& m = slot.meta;
        m.frame = present_frame;
        m.rr = rr;
        m.render_w = op.render_width;
        m.render_h = op.render_height;
        m.output_w = op.output_width;
        m.output_h = op.output_height;
        m.jitter_x = op.jitter_x;
        m.jitter_y = op.jitter_y;
        m.mv_scale_x = op.mv_scale_x;
        m.mv_scale_y = op.mv_scale_y;
        m.low_res_mv = op.low_res_mv;
        m.mv_jittered = op.mv_jittered;
        m.inverted_depth = op.inverted_depth;
        m.reset = op.reset;
        m.pair_id = pair ? pair->pair_id : 0;
        m.pair_first_frame = pair ? pair->pair_first_frame : present_frame;
        m.pair_index = pair ? pair->pair_index : 0;
    }

    VkImageMemoryBarrier2 pre_imgs[3]{};
    uint32_t pre_img_n = 0;
    if (do_color) {
        pre_imgs[pre_img_n++] = make_image_general_barrier(
            op.color->image, op.color->aspects, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    }
    if (do_depth) {
        pre_imgs[pre_img_n++] = make_image_general_barrier(
            op.depth->image, op.depth->aspects, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    }
    if (do_mv) {
        pre_imgs[pre_img_n++] = make_image_general_barrier(
            op.motion_vectors->image, op.motion_vectors->aspects, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    }
    VkBufferMemoryBarrier2 pre_buf =
        make_buffer_barrier(slot.buf.buffer, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT,
                            VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkDependencyInfo pre_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    pre_dep.bufferMemoryBarrierCount = 1;
    pre_dep.pBufferMemoryBarriers = &pre_buf;
    pre_dep.imageMemoryBarrierCount = pre_img_n;
    pre_dep.pImageMemoryBarriers = pre_imgs;
    vkCmdPipelineBarrier2(cmd, &pre_dep);

    if (do_color) {
        VkBufferImageCopy reg{};
        reg.bufferOffset = c_off;
        reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        reg.imageExtent = {c_w, c_h, 1};
        vkCmdCopyImageToBuffer(cmd, op.color->image, VK_IMAGE_LAYOUT_GENERAL, slot.buf.buffer, 1, &reg);
    }
    if (do_depth) {
        VkBufferImageCopy reg{};
        reg.bufferOffset = d_off;
        reg.imageSubresource = {d_aspect, 0, 0, 1};
        reg.imageExtent = {d_w, d_h, 1};
        vkCmdCopyImageToBuffer(cmd, op.depth->image, VK_IMAGE_LAYOUT_GENERAL, slot.buf.buffer, 1, &reg);
    }
    if (do_mv) {
        VkBufferImageCopy reg{};
        reg.bufferOffset = m_off;
        reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        reg.imageExtent = {m_w, m_h, 1};
        vkCmdCopyImageToBuffer(cmd, op.motion_vectors->image, VK_IMAGE_LAYOUT_GENERAL, slot.buf.buffer, 1, &reg);
    }

    VkImageMemoryBarrier2 post_imgs[3]{};
    uint32_t post_img_n = 0;
    if (do_color) {
        post_imgs[post_img_n++] = make_image_general_barrier(
            op.color->image, op.color->aspects, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    }
    if (do_depth) {
        post_imgs[post_img_n++] = make_image_general_barrier(
            op.depth->image, op.depth->aspects, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    }
    if (do_mv) {
        post_imgs[post_img_n++] = make_image_general_barrier(
            op.motion_vectors->image, op.motion_vectors->aspects, VK_PIPELINE_STAGE_2_COPY_BIT,
            VK_ACCESS_2_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    }
    VkBufferMemoryBarrier2 post_buf =
        make_buffer_barrier(slot.buf.buffer, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
    VkDependencyInfo post_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    post_dep.bufferMemoryBarrierCount = 1;
    post_dep.pBufferMemoryBarriers = &post_buf;
    post_dep.imageMemoryBarrierCount = post_img_n;
    post_dep.pImageMemoryBarriers = post_imgs;
    vkCmdPipelineBarrier2(cmd, &post_dep);

    return slot_idx;
}

void RenderSanitySentinel::on_dlss_recording_retired(uint32_t slot_idx) {
    if (slot_idx >= kDlssSlots)
        return;
    std::lock_guard<std::mutex> lk(mu_);
    DlssSlot& s = dlss_slots_[slot_idx];
    if (!s.in_use || s.analyzed || s.pending_analysis)
        return;
    s.pending_analysis = true;
    enqueue_job_locked({Job::Kind::Dlss, slot_idx});
}

void RenderSanitySentinel::release_dlss_recording(uint32_t slot_idx) noexcept {
    if (slot_idx >= kDlssSlots)
        return;
    std::lock_guard<std::mutex> lk(mu_);
    DlssSlot& s = dlss_slots_[slot_idx];
    s.recording_alive = false;
    if (!s.pending_analysis)
        s.in_use = false;
}

void RenderSanitySentinel::emit_color_report(const char* target_name, uint64_t frame, VkFormat fmt, uint32_t width,
                                             uint32_t height, const ColorSanityReport& rep, bool warn_degenerate) {
    if (rep.nan_inf_pixels > 0) {
        nan_inf_events_.fetch_add(1, std::memory_order_relaxed);
        nan_pixels_total_.fetch_add(rep.nan_pixels, std::memory_order_relaxed);
        inf_pixels_total_.fetch_add(rep.inf_pixels, std::memory_order_relaxed);
        nan_channels_total_.fetch_add(rep.nan_channels, std::memory_order_relaxed);
        inf_channels_total_.fetch_add(rep.inf_channels, std::memory_order_relaxed);
        DIAG(gpu_render_sanity_anomaly,
             "kind=nan_inf target=%s frame=%llu fmt=%d w=%u h=%u pixels=%llu nan=%llu inf=%llu nan_ch=%llu inf_ch=%llu",
             target_name, static_cast<unsigned long long>(frame), int(fmt), width, height,
             static_cast<unsigned long long>(rep.nan_inf_pixels), static_cast<unsigned long long>(rep.nan_pixels),
             static_cast<unsigned long long>(rep.inf_pixels), static_cast<unsigned long long>(rep.nan_channels),
             static_cast<unsigned long long>(rep.inf_channels));
    }
    if (rep.fp16_sat_pixels >= 16u) {
        hdr_fp16_sat_warnings_.fetch_add(1, std::memory_order_relaxed);
        DIAG(gpu_render_sanity_warning,
             "kind=hdr_fp16_sat target=%s frame=%llu fmt=%d w=%u h=%u count=%llu peak=%.1f,%.1f,%.1f", target_name,
             static_cast<unsigned long long>(frame), int(fmt), width, height,
             static_cast<unsigned long long>(rep.fp16_sat_pixels), rep.peak_hdr_rgb[0], rep.peak_hdr_rgb[1],
             rep.peak_hdr_rgb[2]);
    }
    if (rep.chroma_spike_pixels >= 100u) {
        hdr_chroma_spike_warnings_.fetch_add(1, std::memory_order_relaxed);
        DIAG(gpu_render_sanity_warning,
             "kind=hdr_chroma_spike target=%s frame=%llu fmt=%d w=%u h=%u count=%llu peak=%.2f,%.2f,%.2f", target_name,
             static_cast<unsigned long long>(frame), int(fmt), width, height,
             static_cast<unsigned long long>(rep.chroma_spike_pixels), rep.peak_hdr_rgb[0], rep.peak_hdr_rgb[1],
             rep.peak_hdr_rgb[2]);
    }
    if (!warn_degenerate)
        return;
    if (rep.all_magenta) {
        all_magenta_warnings_.fetch_add(1, std::memory_order_relaxed);
        DIAG(gpu_render_sanity_warning,
             "kind=all_magenta target=%s frame=%llu fmt=%d w=%u h=%u magenta=%llu total=%llu", target_name,
             static_cast<unsigned long long>(frame), int(fmt), width, height,
             static_cast<unsigned long long>(rep.magenta_pixels), static_cast<unsigned long long>(rep.pixels_checked));
    } else if (rep.constant_frame) {
        constant_frame_warnings_.fetch_add(1, std::memory_order_relaxed);
        DIAG(gpu_render_sanity_warning,
             "kind=constant_frame target=%s frame=%llu fmt=%d w=%u h=%u all_black=%u rgb=%.3f,%.3f,%.3f", target_name,
             static_cast<unsigned long long>(frame), int(fmt), width, height, unsigned(rep.all_black), rep.first_rgb[0],
             rep.first_rgb[1], rep.first_rgb[2]);
    }
}

void RenderSanitySentinel::emit_depth_report(uint64_t frame, VkFormat fmt, uint32_t width, uint32_t height,
                                             const DepthSanityReport& rep) {
    if (rep.nan_inf_pixels > 0) {
        nan_inf_events_.fetch_add(1, std::memory_order_relaxed);
        nan_pixels_total_.fetch_add(rep.nan_pixels, std::memory_order_relaxed);
        inf_pixels_total_.fetch_add(rep.inf_pixels, std::memory_order_relaxed);
        nan_channels_total_.fetch_add(rep.nan_pixels, std::memory_order_relaxed);
        inf_channels_total_.fetch_add(rep.inf_pixels, std::memory_order_relaxed);
        DIAG(gpu_render_sanity_anomaly,
             "kind=nan_inf target=dlss_depth frame=%llu fmt=%d w=%u h=%u pixels=%llu nan=%llu inf=%llu nan_ch=%llu "
             "inf_ch=%llu",
             static_cast<unsigned long long>(frame), int(fmt), width, height,
             static_cast<unsigned long long>(rep.nan_inf_pixels), static_cast<unsigned long long>(rep.nan_pixels),
             static_cast<unsigned long long>(rep.inf_pixels), static_cast<unsigned long long>(rep.nan_pixels),
             static_cast<unsigned long long>(rep.inf_pixels));
    }
    if (rep.flat_depth) {
        flat_depth_warnings_.fetch_add(1, std::memory_order_relaxed);
        DIAG(gpu_render_sanity_warning, "kind=flat_depth target=dlss_depth frame=%llu fmt=%d w=%u h=%u depth=%.6g",
             static_cast<unsigned long long>(frame), int(fmt), width, height, double(rep.min_depth));
    }
}

void RenderSanitySentinel::emit_mv_report(uint64_t frame, VkFormat fmt, uint32_t width, uint32_t height,
                                          const MvSanityReport& rep) {
    if (rep.nan_inf_pixels > 0) {
        nan_inf_events_.fetch_add(1, std::memory_order_relaxed);
        nan_pixels_total_.fetch_add(rep.nan_pixels, std::memory_order_relaxed);
        inf_pixels_total_.fetch_add(rep.inf_pixels, std::memory_order_relaxed);
        nan_channels_total_.fetch_add(rep.nan_channels, std::memory_order_relaxed);
        inf_channels_total_.fetch_add(rep.inf_channels, std::memory_order_relaxed);
        DIAG(gpu_render_sanity_anomaly,
             "kind=nan_inf target=dlss_mv frame=%llu fmt=%d w=%u h=%u pixels=%llu nan=%llu inf=%llu nan_ch=%llu "
             "inf_ch=%llu",
             static_cast<unsigned long long>(frame), int(fmt), width, height,
             static_cast<unsigned long long>(rep.nan_inf_pixels), static_cast<unsigned long long>(rep.nan_pixels),
             static_cast<unsigned long long>(rep.inf_pixels), static_cast<unsigned long long>(rep.nan_channels),
             static_cast<unsigned long long>(rep.inf_channels));
    }
    if (rep.exploding_mv) {
        exploding_mv_warnings_.fetch_add(1, std::memory_order_relaxed);
        DIAG(gpu_render_sanity_warning,
             "kind=exploding_mv target=dlss_mv frame=%llu fmt=%d w=%u h=%u count=%llu max_abs=%.3f limit=%.1f",
             static_cast<unsigned long long>(frame), int(fmt), width, height,
             static_cast<unsigned long long>(rep.exploding_pixels), double(rep.max_abs_mv), double(rep.threshold));
    }
}

void RenderSanitySentinel::process_color_slot(uint32_t slot_idx) {
    const ColorSlot& slot = color_slots_[slot_idx];
    if (slot.buf.map && slot.bytes > 0) {
        const ColorSanityReport rep =
            analyze_color_sanity(slot.format, slot.width, slot.height, slot.buf.map, size_t(slot.bytes));
        color_checks_.fetch_add(1, std::memory_order_relaxed);
        emit_color_report("color", slot.frame, slot.format, slot.width, slot.height, rep, /*warn_degenerate=*/true);
    }
}

namespace {
bool write_file(const std::string& path, const void* data, size_t n) {
    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f)
        return false;
    const bool ok = (n == 0 || std::fwrite(data, 1, n, f) == n);
    if (std::fclose(f) != 0 || !ok || std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::remove(tmp.c_str());
        return false;
    }
    return true;
}
} // namespace

void RenderSanitySentinel::write_dlss_dump(uint32_t slot_idx) {
    const DlssSlot& slot = dlss_slots_[slot_idx];
    const auto* base = static_cast<const uint8_t*>(slot.buf.map);
    if (!base || slot.dump_dir.empty())
        return;
    char prefix[64];
    std::snprintf(prefix, sizeof prefix, "/dlss-f%llu-", static_cast<unsigned long long>(slot.frame));
    const std::string stem = slot.dump_dir + prefix;
    std::string written;
    unsigned files = 0;
    auto put = [&](const std::string& name, const void* data, size_t n) {
        if (write_file(stem + name, data, n)) {
            ++files;
            if (!written.empty())
                written += ',';
            written += name;
        }
    };
    auto put_png = [&](const std::string& name, uint32_t w, uint32_t h, const std::vector<uint8_t>& rgba) {
        if (rgba.size() < size_t(w) * h * 4)
            return;
        const std::vector<uint8_t> png = dlss_dump::encode_png_rgba(w, h, rgba.data());
        if (!png.empty())
            put(name, png.data(), png.size());
    };
    unsigned long long zero = 0, moving = 0, nonfinite = 0;
    double p99 = 0.0;
    if (slot.has_mv && slot.mv_bytes > 0) {
        const uint8_t* px = base + slot.mv_offset;
        std::vector<float> xy;
        const bool decoded = dlss_dump::decode_mv(slot.mv_fmt, slot.mv_w, slot.mv_h, px, size_t(slot.mv_bytes), xy);
        dlss_dump::MvPicture pic;
        if (decoded) {
            pic = dlss_dump::picture_mv(xy, slot.mv_w, slot.mv_h, slot.mv_scale_x, slot.mv_scale_y);
            put_png("mv.png", slot.mv_w, slot.mv_h, pic.heat_rgba);
            put_png("mv-zero.png", slot.mv_w, slot.mv_h, pic.zero_rgba);
            zero = pic.zero, moving = pic.moving, nonfinite = pic.nonfinite, p99 = pic.robust_max;
        }
        put("mv.bin", px, size_t(slot.mv_bytes));
        const std::string txt = dlss_dump::describe("motion_vectors", slot.mv_fmt, slot.mv_w, slot.mv_h, slot.mv_bpp,
                                                    slot.meta, decoded ? &pic : nullptr);
        put("mv.txt", txt.data(), txt.size());
    }
    if (slot.has_color && slot.color_bytes > 0) {
        const uint8_t* px = base + slot.color_offset;
        put_png("color.png", slot.color_w, slot.color_h,
                dlss_dump::picture_color(slot.color_fmt, slot.color_w, slot.color_h, px, size_t(slot.color_bytes)));
        put("color.bin", px, size_t(slot.color_bytes));
        const std::string txt =
            dlss_dump::describe("color", slot.color_fmt, slot.color_w, slot.color_h, slot.color_bpp, slot.meta);
        put("color.txt", txt.data(), txt.size());
    }
    if (slot.has_depth && slot.depth_bytes > 0) {
        const uint8_t* px = base + slot.depth_offset;
        put_png("depth.png", slot.depth_w, slot.depth_h,
                dlss_dump::picture_depth(slot.depth_fmt, slot.depth_w, slot.depth_h, px, size_t(slot.depth_bytes),
                                         slot.meta.inverted_depth));
        put("depth.bin", px, size_t(slot.depth_bytes));
        const std::string txt =
            dlss_dump::describe("depth", slot.depth_fmt, slot.depth_w, slot.depth_h, slot.depth_bpp, slot.meta);
        put("depth.txt", txt.data(), txt.size());
    }
    char quoted[768];
    DIAG_ALWAYS(gfx_capture_burst,
                "what=dlss_inputs written=%u frame=%llu upscaler=%s prefix=%s files=%s mv=%ux%u fmt=%d "
                "mv_scale=%.3fx%.3f zero=%llu moving=%llu nonfinite=%llu p99_px=%.3f",
                files, static_cast<unsigned long long>(slot.frame), slot.meta.rr ? "dlss_rr" : "dlss_sr",
                diag::quote(quoted, sizeof quoted, stem.c_str()), written.c_str(), slot.mv_w, slot.mv_h,
                int(slot.mv_fmt), double(slot.mv_scale_x), double(slot.mv_scale_y), zero, moving, nonfinite, p99);
    if (slot.meta.pair_index == 1) {
        // One line per pair: what tools/vkx_mv_reproject takes (the two prefixes).
        char first[64];
        std::snprintf(first, sizeof first, "/dlss-f%llu-", static_cast<unsigned long long>(slot.meta.pair_first_frame));
        const std::string first_stem = slot.dump_dir + first;
        char q1[768];
        DIAG_ALWAYS(gfx_capture_burst,
                    "what=dlss_input_pair pair=%llu first=%llu second=%llu consecutive=%d "
                    "jitter1=%.4f,%.4f mv_jittered=%d first_prefix=%s second_prefix=%s",
                    static_cast<unsigned long long>(slot.meta.pair_id),
                    static_cast<unsigned long long>(slot.meta.pair_first_frame),
                    static_cast<unsigned long long>(slot.frame), int(slot.frame == slot.meta.pair_first_frame + 1),
                    double(slot.meta.jitter_x), double(slot.meta.jitter_y), int(slot.meta.mv_jittered),
                    diag::quote(q1, sizeof q1, first_stem.c_str()), diag::quote(quoted, sizeof quoted, stem.c_str()));
    }
}

void RenderSanitySentinel::process_dlss_slot(uint32_t slot_idx) {
    const DlssSlot& slot = dlss_slots_[slot_idx];
    const auto* base = static_cast<const uint8_t*>(slot.buf.map);
    if (!base)
        return;
    if (slot.dump) {
        write_dlss_dump(slot_idx);
        return;
    }
    dlss_checks_.fetch_add(1, std::memory_order_relaxed);
    if (slot.has_color && slot.color_bytes > 0) {
        const ColorSanityReport rep = analyze_color_sanity(slot.color_fmt, slot.color_w, slot.color_h,
                                                           base + slot.color_offset, size_t(slot.color_bytes));
        emit_color_report("dlss_color", slot.frame, slot.color_fmt, slot.color_w, slot.color_h, rep,
                          /*warn_degenerate=*/false);
    }
    if (slot.has_depth && slot.depth_bytes > 0) {
        const DepthSanityReport rep = analyze_depth_sanity(slot.depth_fmt, slot.depth_w, slot.depth_h,
                                                           base + slot.depth_offset, size_t(slot.depth_bytes));
        emit_depth_report(slot.frame, slot.depth_fmt, slot.depth_w, slot.depth_h, rep);
    }
    if (slot.has_mv && slot.mv_bytes > 0) {
        const MvSanityReport rep = analyze_mv_sanity(slot.mv_fmt, slot.mv_w, slot.mv_h, base + slot.mv_offset,
                                                     size_t(slot.mv_bytes), slot.mv_scale_x, slot.mv_scale_y);
        emit_mv_report(slot.frame, slot.mv_fmt, slot.mv_w, slot.mv_h, rep);
    }
}

void RenderSanitySentinel::worker_loop() {
    diag::set_thread_name("render_sanity_sentinel");
    for (;;) {
        Job job{};
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stopping_ || !queue_.empty(); });
            if (queue_.empty())
                return;
            job = queue_.front();
            queue_.pop_front();
            ++active_jobs_;
        }

        if (job.kind == Job::Kind::Color)
            process_color_slot(job.slot);
        else
            process_dlss_slot(job.slot);

        {
            std::lock_guard<std::mutex> lk(mu_);
            if (job.kind == Job::Kind::Color) {
                color_slots_[job.slot].in_use = false;
            } else {
                DlssSlot& s = dlss_slots_[job.slot];
                s.pending_analysis = false;
                s.analyzed = true;
                if (!s.recording_alive)
                    s.in_use = false;
            }
            --active_jobs_;
            if (queue_.empty() && active_jobs_ == 0)
                idle_cv_.notify_all();
        }
    }
}

void RenderSanitySentinel::wait_idle() {
    std::unique_lock<std::mutex> lk(mu_);
    idle_cv_.wait(lk, [&] { return queue_.empty() && active_jobs_ == 0; });
}

void RenderSanitySentinel::shutdown() {
    enabled_.store(false, std::memory_order_release);
    if (worker_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stopping_ = true;
        }
        cv_.notify_all();
        worker_.join();
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        stopping_ = false;
        queue_.clear();
        active_jobs_ = 0;
        for (ColorSlot& s : color_slots_)
            s.in_use = false;
        for (DlssSlot& s : dlss_slots_) {
            s.in_use = false;
            s.recording_alive = false;
            s.analyzed = false;
            s.pending_analysis = false;
        }
    }
    for (ColorSlot& s : color_slots_)
        free_staging_buffer(s.buf);
    for (DlssSlot& s : dlss_slots_)
        free_staging_buffer(s.buf);
}

RenderSanityStats RenderSanitySentinel::stats() const noexcept {
    return {
        color_checks_.load(std::memory_order_relaxed),
        dlss_checks_.load(std::memory_order_relaxed),
        nan_inf_events_.load(std::memory_order_relaxed),
        nan_pixels_total_.load(std::memory_order_relaxed),
        inf_pixels_total_.load(std::memory_order_relaxed),
        nan_channels_total_.load(std::memory_order_relaxed),
        inf_channels_total_.load(std::memory_order_relaxed),
        constant_frame_warnings_.load(std::memory_order_relaxed),
        all_magenta_warnings_.load(std::memory_order_relaxed),
        hdr_chroma_spike_warnings_.load(std::memory_order_relaxed),
        hdr_fp16_sat_warnings_.load(std::memory_order_relaxed),
        flat_depth_warnings_.load(std::memory_order_relaxed),
        exploding_mv_warnings_.load(std::memory_order_relaxed),
        allocated_staging_bytes_.load(std::memory_order_relaxed),
    };
}

} // namespace host::gfx
