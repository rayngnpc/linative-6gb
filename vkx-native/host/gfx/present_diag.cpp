#include "gfx/present_diag.h"

#include <SDL3/SDL_video.h>

#include <algorithm>
#include <cstring>

namespace host::gfx {

const char* present_mode_name(VkPresentModeKHR mode) noexcept {
    switch (mode) {
    case VK_PRESENT_MODE_FIFO_KHR:
        return "fifo";
    case VK_PRESENT_MODE_MAILBOX_KHR:
        return "mailbox";
    case VK_PRESENT_MODE_IMMEDIATE_KHR:
        return "immediate";
    case VK_PRESENT_MODE_FIFO_RELAXED_KHR:
        return "fifo_relaxed";
    case VK_PRESENT_MODE_FIFO_LATEST_READY_KHR:
        return "fifo_latest_ready";
    default:
        return "other";
    }
}

std::string window_flag_names(uint64_t flags) {
    static constexpr std::pair<uint64_t, const char*> kNames[] = {
        {SDL_WINDOW_FULLSCREEN, "fullscreen"}, {SDL_WINDOW_HIDDEN, "hidden"},
        {SDL_WINDOW_MINIMIZED, "minimized"},   {SDL_WINDOW_OCCLUDED, "occluded"},
        {SDL_WINDOW_MAXIMIZED, "maximized"},   {SDL_WINDOW_INPUT_FOCUS, "focus"},
        {SDL_WINDOW_BORDERLESS, "borderless"},
    };
    std::string out;
    for (const auto& [bit, name] : kNames) {
        if ((flags & bit) == 0)
            continue;
        if (!out.empty())
            out += ',';
        out += name;
    }
    return out.empty() ? std::string("none") : out;
}

std::string quoted_field(const char* text) {
    std::string out;
    if (!text)
        return out;
    for (const char* p = text; *p && out.size() < 64; ++p) {
        const unsigned char c = static_cast<unsigned char>(*p);
        out += c == '"' ? '\'' : (c < 0x20 || c == 0x7f) ? '?' : char(c);
    }
    return out;
}

const char* present_skip_name(PresentSkip why) noexcept {
    switch (why) {
    case PresentSkip::none:
        return "none";
    case PresentSkip::hidden_window:
        return "hidden_window";
    case PresentSkip::untransferable:
        return "untransferable";
    case PresentSkip::zero_surface:
        return "zero_surface";
    }
    return "none";
}

PresentSkipLog::Change PresentSkipLog::note(PresentSkip why) noexcept {
    Change c{};
    if (why == current_) {
        if (why != PresentSkip::none)
            ++count_;
        return c;
    }
    if (current_ != PresentSkip::none) {
        c.ended = true;
        c.ended_reason = current_;
        c.ended_count = count_;
    }
    current_ = why;
    count_ = 0;
    if (why != PresentSkip::none) {
        c.started = true;
        c.reason = why;
        count_ = 1;
    }
    return c;
}

uint32_t picture_sample_texel_bytes(VkFormat format) noexcept {
    switch (format) {
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
        return 4;
    case VK_FORMAT_R16G16B16A16_SFLOAT:
        return 8;
    default:
        return 0;
    }
}

uint32_t picture_sample_regions(uint32_t width, uint32_t height, VkFormat format, VkDeviceSize buffer_offset,
                                VkBufferImageCopy (&out)[kPictureSamples]) noexcept {
    const uint32_t texel = picture_sample_texel_bytes(format);
    if (width == 0 || height == 0 || texel == 0)
        return 0;
    uint32_t n = 0;
    for (uint32_t gy = 0; gy < kPictureSampleGrid; ++gy) {
        for (uint32_t gx = 0; gx < kPictureSampleGrid; ++gx) {
            // The centre of each grid cell, inside the image whatever its size.
            const uint32_t x = std::min(width - 1, uint32_t((uint64_t(2 * gx + 1) * width) / (2 * kPictureSampleGrid)));
            const uint32_t y =
                std::min(height - 1, uint32_t((uint64_t(2 * gy + 1) * height) / (2 * kPictureSampleGrid)));
            VkBufferImageCopy r{};
            r.bufferOffset = buffer_offset + VkDeviceSize(n) * texel;
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.imageOffset = {int32_t(x), int32_t(y), 0};
            r.imageExtent = {1, 1, 1};
            out[n++] = r;
        }
    }
    return n;
}

namespace {

float half_to_float(uint16_t h) noexcept {
    const uint32_t sign = uint32_t(h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else { // subnormal
            int e = -1;
            do {
                ++e;
                mant <<= 1;
            } while ((mant & 0x400) == 0);
            bits = sign | uint32_t(127 - 15 - e) << 23 | (mant & 0x3ff) << 13;
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | mant << 13;
    } else {
        bits = sign | (exp + 127 - 15) << 23 | mant << 13;
    }
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

} // namespace

PictureSample classify_picture_sample(const void* texels, uint32_t count, VkFormat format) noexcept {
    PictureSample s{};
    const uint32_t texel = picture_sample_texel_bytes(format);
    if (!texels || texel == 0 || count == 0)
        return s;
    s.read = true;
    const auto* p = static_cast<const uint8_t*>(texels);
    double sum = 0;
    for (uint32_t i = 0; i < count; ++i, p += texel) {
        float m = 0;
        bool lit = false;
        if (texel == 4) {
            uint32_t v;
            std::memcpy(&v, p, 4);
            if (format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 || format == VK_FORMAT_A2R10G10B10_UNORM_PACK32) {
                const uint32_t c[3] = {v & 0x3ff, (v >> 10) & 0x3ff, (v >> 20) & 0x3ff};
                lit = (c[0] | c[1] | c[2]) != 0;
                m = float(std::max({c[0], c[1], c[2]})) / 1023.0f;
            } else { // RGBA8 or BGRA8: alpha is the fourth byte either way
                lit = (p[0] | p[1] | p[2]) != 0;
                m = float(std::max({p[0], p[1], p[2]})) / 255.0f;
            }
        } else {
            uint16_t h[3];
            std::memcpy(h, p, sizeof h);
            float c[3];
            for (int k = 0; k < 3; ++k) {
                c[k] = half_to_float(h[k]);
                if (!(c[k] > 0.0f)) // negative, zero or NaN: no light
                    c[k] = 0.0f;
            }
            m = std::max({c[0], c[1], c[2]});
            lit = m > 0.0f;
        }
        if (lit)
            ++s.lit;
        s.max_value = std::max(s.max_value, m);
        sum += m;
    }
    s.mean_value = float(sum / count);
    return s;
}

} // namespace host::gfx
