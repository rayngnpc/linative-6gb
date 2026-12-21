#include "diag/diag.h"
#include "gfx/frame_capture.h"
#include "gfx/frame_capture_internal.h"

#include "gfx/vk_backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

namespace host::gfx {

using namespace frame_capture_detail;

namespace {

inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = uint32_t(h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3FFu;
            bits = sign | (uint32_t(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

inline float ufloat_to_f32(uint32_t v, uint32_t mant_bits) noexcept {
    const uint32_t mant_mask = (1u << mant_bits) - 1u;
    const uint32_t exp = (v >> mant_bits) & 0x1Fu;
    const uint32_t mant = v & mant_mask;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = 0;
        } else {
            uint32_t m = mant;
            int e = -14;
            const uint32_t lead = 1u << mant_bits;
            while ((m & lead) == 0) {
                m <<= 1;
                --e;
            }
            m &= mant_mask;
            bits = (uint32_t(e + 127) << 23) | (m << (23 - mant_bits));
        }
    } else if (exp == 31) {
        bits = 0x7F800000u | (mant << (23 - mant_bits));
    } else {
        bits = ((exp + 112u) << 23) | (mant << (23 - mant_bits));
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

inline float snorm8(int8_t v) noexcept {
    return std::max(-1.0f, float(v) / 127.0f);
}
inline float snorm16(int16_t v) noexcept {
    return std::max(-1.0f, float(v) / 32767.0f);
}

bool is_float_hdr_format(VkFormat fmt) noexcept {
    switch (fmt) {
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
    case VK_FORMAT_R32G32B32A32_SFLOAT:
    case VK_FORMAT_R32G32_SFLOAT:
    case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_R16G16_SFLOAT:
    case VK_FORMAT_R16_SFLOAT:
        return true;
    default:
        return false;
    }
}

uint32_t format_channels(VkFormat fmt) noexcept {
    switch (fmt) {
    case VK_FORMAT_R8_UNORM:
    case VK_FORMAT_R8_SNORM:
    case VK_FORMAT_R8_UINT:
    case VK_FORMAT_R16_UNORM:
    case VK_FORMAT_R16_SNORM:
    case VK_FORMAT_R16_UINT:
    case VK_FORMAT_R16_SFLOAT:
    case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_R32_UINT:
    case VK_FORMAT_R32_SINT:
        return 1;
    case VK_FORMAT_R8G8_UNORM:
    case VK_FORMAT_R8G8_SNORM:
    case VK_FORMAT_R8G8_UINT:
    case VK_FORMAT_R16G16_UNORM:
    case VK_FORMAT_R16G16_SNORM:
    case VK_FORMAT_R16G16_UINT:
    case VK_FORMAT_R16G16_SFLOAT:
    case VK_FORMAT_R32G32_SFLOAT:
    case VK_FORMAT_R32G32_UINT:
        return 2;
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
        return 3;
    default:
        return 4;
    }
}

const char* role_name(FrameCaptureSlice::Role r) noexcept {
    switch (r) {
    case FrameCaptureSlice::Role::Rtv:
        return "rtv";
    case FrameCaptureSlice::Role::Uav:
        return "uav";
    case FrameCaptureSlice::Role::UavPre:
        return "uav_pre";
    case FrameCaptureSlice::Role::Srv:
        return "srv";
    }
    return "unk";
}

const char* kind_name(FrameCaptureOp::Kind k) noexcept {
    switch (k) {
    case FrameCaptureOp::Kind::RenderPass:
        return "RENDER";
    case FrameCaptureOp::Kind::Dispatch:
        return "DISPATCH";
    case FrameCaptureOp::Kind::DispatchIndirect:
        return "DISPATCH_INDIRECT";
    case FrameCaptureOp::Kind::MeshArguments:
        return "MESH_ARGUMENTS";
    case FrameCaptureOp::Kind::GraphicsPacket:
        return "GRAPHICS_PACKET";
    case FrameCaptureOp::Kind::DrawInputs:
        return "DRAW_INPUTS";
    }
    return "UNKNOWN";
}

struct ImageStats {
    float min_v[4] = {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(),
                      std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()};
    float max_v[4] = {-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                      -std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
    double sum_v[4] = {};
    uint64_t finite_cnt = 0;
    uint64_t nan_cnt = 0;
    uint64_t inf_cnt = 0;
    uint64_t neg_cnt = 0;
    uint64_t gt10_cnt = 0;
    uint64_t gt100_cnt = 0;
    uint64_t gt1000_cnt = 0;
    uint64_t blue_spike_cnt = 0;
    uint64_t chroma_spike_cnt = 0;
    uint64_t fp16_sat_cnt = 0;
    uint32_t peak_x = 0, peak_y = 0;
    float peak_rgba[4] = {};
    float peak_score = -std::numeric_limits<float>::infinity();
    bool has_peak = false;
};

uint8_t tonemap_channel(float v, bool hdr) noexcept {
    if (!std::isfinite(v) || v <= 0.0f)
        return 0;
    float t = hdr ? (v / (1.0f + v)) : std::min(1.0f, v);
    if (hdr)
        t = std::pow(t, 1.0f / 2.2f);
    const int iv = int(std::lround(std::clamp(t, 0.0f, 1.0f) * 255.0f));
    return uint8_t(std::clamp(iv, 0, 255));
}

void analyze_and_write_ppm(const FrameCaptureSlice& s, ImageStats& st, const std::string& ppm_path) {
    const auto* base = static_cast<const uint8_t*>(s.map);
    const uint32_t w = s.width, h = s.height, bpp = s.bpp;
    const uint32_t ch = format_channels(s.vk_format);
    const bool hdr = is_float_hdr_format(s.vk_format);

    const uint32_t stride = std::max(1u, w / 640u);
    const uint32_t out_w = (w + stride - 1u) / stride;
    const uint32_t out_h = (h + stride - 1u) / stride;
    std::vector<uint8_t> rgb;
    if (!ppm_path.empty())
        rgb.resize(size_t(out_w) * out_h * 3u, 0);

    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* row = base + size_t(y) * w * bpp;
        const bool sample_y = !ppm_path.empty() && (y % stride == 0);
        const uint32_t oy = y / stride;
        for (uint32_t x = 0; x < w; ++x) {
            float v[4] = {};
            FrameCapture::decode_texel(s.vk_format, row + size_t(x) * bpp, v);
            bool any_nan = false, any_inf = false;
            for (uint32_t c = 0; c < ch; ++c) {
                if (std::isnan(v[c]))
                    any_nan = true;
                else if (std::isinf(v[c]))
                    any_inf = true;
            }
            if (any_nan) {
                ++st.nan_cnt;
                if (!st.has_peak) {
                    st.has_peak = true;
                    st.peak_x = x;
                    st.peak_y = y;
                    std::memcpy(st.peak_rgba, v, sizeof v);
                }
            } else if (any_inf) {
                ++st.inf_cnt;
                if (!st.has_peak) {
                    st.has_peak = true;
                    st.peak_x = x;
                    st.peak_y = y;
                    std::memcpy(st.peak_rgba, v, sizeof v);
                }
            } else {
                ++st.finite_cnt;
                bool any_neg = false;
                float mx = -std::numeric_limits<float>::infinity();
                for (uint32_t c = 0; c < 4; ++c) {
                    if (v[c] < st.min_v[c])
                        st.min_v[c] = v[c];
                    if (v[c] > st.max_v[c])
                        st.max_v[c] = v[c];
                    st.sum_v[c] += double(v[c]);
                    if (c < ch) {
                        if (v[c] < 0.0f)
                            any_neg = true;
                        if (c < 3 && v[c] > mx)
                            mx = v[c];
                    }
                }
                if (any_neg)
                    ++st.neg_cnt;
                if (mx > 10.0f) {
                    ++st.gt10_cnt;
                    if (mx > 100.0f) {
                        ++st.gt100_cnt;
                        if (mx > 1000.0f)
                            ++st.gt1000_cnt;
                    }
                }
                if (ch >= 3 && v[2] > 5.0f && v[2] > 3.0f * std::max({v[0], v[1], 0.01f}))
                    ++st.blue_spike_cnt;
                if (hdr && ch >= 3) {
                    if ((v[0] > 5.0f && v[0] > 3.0f * std::max({v[1], v[2], 0.01f})) ||
                        (v[1] > 5.0f && v[1] > 3.0f * std::max({v[0], v[2], 0.01f})) ||
                        (v[2] > 5.0f && v[2] > 3.0f * std::max({v[0], v[1], 0.01f})))
                        ++st.chroma_spike_cnt;
                    if (mx >= 60000.0f)
                        ++st.fp16_sat_cnt;
                }
                if (mx > st.peak_score) {
                    st.peak_score = mx;
                    st.has_peak = true;
                    st.peak_x = x;
                    st.peak_y = y;
                    std::memcpy(st.peak_rgba, v, sizeof v);
                }
            }
            if (sample_y && (x % stride == 0)) {
                const uint32_t ox = x / stride;
                uint8_t* dst = rgb.data() + (size_t(oy) * out_w + ox) * 3u;
                if (any_nan) {
                    dst[0] = 255;
                    dst[1] = 0;
                    dst[2] = 255;
                } else if (any_inf) {
                    dst[0] = 0;
                    dst[1] = 255;
                    dst[2] = 255;
                } else if (ch == 1) {
                    const uint8_t g = tonemap_channel(v[0], hdr);
                    dst[0] = dst[1] = dst[2] = g;
                } else if (ch == 2) {
                    dst[0] = tonemap_channel(v[0], hdr);
                    dst[1] = tonemap_channel(v[1], hdr);
                    dst[2] = 0;
                } else {
                    dst[0] = tonemap_channel(v[0], hdr);
                    dst[1] = tonemap_channel(v[1], hdr);
                    dst[2] = tonemap_channel(v[2], hdr);
                }
            }
        }
    }
    if (!ppm_path.empty()) {
        const std::string tmp = ppm_path + ".tmp";
        if (FILE* f = std::fopen(tmp.c_str(), "wb")) {
            std::fprintf(f, "P6\n%u %u\n255\n", out_w, out_h);
            std::fwrite(rgb.data(), 1, rgb.size(), f);
            std::fclose(f);
            std::rename(tmp.c_str(), ppm_path.c_str());
        }
    }
}

void write_raw_file(const FrameCaptureSlice& s, const std::string& raw_path) {
    const std::string tmp = raw_path + ".tmp";
    if (FILE* f = std::fopen(tmp.c_str(), "wb")) {
        std::fwrite(s.map, 1, size_t(s.bytes), f);
        std::fclose(f);
        std::rename(tmp.c_str(), raw_path.c_str());
    }
}

// Bytes of this process's memory at an address that may not be mapped: false if any of them cannot be read.
// Bytes of this process's memory at an address that may not be mapped or readable: false if any of them cannot be
// read. The kernel does the copy (through a pipe), so a bad page is an error and not a fault, and the card's
// CPU-visible memory placed at the game's addresses, a device mapping, is read like any other.

} // namespace

uint32_t FrameCapture::format_texel_bytes(VkFormat fmt) noexcept {
    switch (fmt) {
    case VK_FORMAT_R8_UNORM:
    case VK_FORMAT_R8_SNORM:
    case VK_FORMAT_R8_UINT:
        return 1;
    case VK_FORMAT_R8G8_UNORM:
    case VK_FORMAT_R8G8_SNORM:
    case VK_FORMAT_R8G8_UINT:
    case VK_FORMAT_R16_UNORM:
    case VK_FORMAT_R16_SNORM:
    case VK_FORMAT_R16_UINT:
    case VK_FORMAT_R16_SFLOAT:
        return 2;
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_R8G8B8A8_SNORM:
    case VK_FORMAT_R8G8B8A8_UINT:
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_A2B10G10R10_UINT_PACK32:
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
    case VK_FORMAT_R16G16_UNORM:
    case VK_FORMAT_R16G16_SNORM:
    case VK_FORMAT_R16G16_UINT:
    case VK_FORMAT_R16G16_SFLOAT:
    case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_R32_UINT:
    case VK_FORMAT_R32_SINT:
        return 4;
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R16G16B16A16_UNORM:
    case VK_FORMAT_R16G16B16A16_SNORM:
    case VK_FORMAT_R16G16B16A16_UINT:
    case VK_FORMAT_R32G32_SFLOAT:
    case VK_FORMAT_R32G32_UINT:
        return 8;
    case VK_FORMAT_R32G32B32A32_SFLOAT:
    case VK_FORMAT_R32G32B32A32_UINT:
        return 16;
    default:
        return 0;
    }
}

void FrameCapture::decode_texel(VkFormat fmt, const uint8_t* px, float out[4]) noexcept {
    out[0] = out[1] = out[2] = 0.0f;
    out[3] = 1.0f;
    switch (fmt) {
    case VK_FORMAT_R8_UNORM:
        out[0] = float(px[0]) / 255.0f;
        break;
    case VK_FORMAT_R8_SNORM:
        out[0] = snorm8(int8_t(px[0]));
        break;
    case VK_FORMAT_R8_UINT:
        out[0] = float(px[0]);
        break;
    case VK_FORMAT_R8G8_UNORM:
        out[0] = float(px[0]) / 255.0f;
        out[1] = float(px[1]) / 255.0f;
        break;
    case VK_FORMAT_R8G8_SNORM:
        out[0] = snorm8(int8_t(px[0]));
        out[1] = snorm8(int8_t(px[1]));
        break;
    case VK_FORMAT_R8G8_UINT:
        out[0] = float(px[0]);
        out[1] = float(px[1]);
        break;
    case VK_FORMAT_R16_UNORM: {
        uint16_t v;
        std::memcpy(&v, px, 2);
        out[0] = float(v) / 65535.0f;
        break;
    }
    case VK_FORMAT_R16_SNORM: {
        int16_t v;
        std::memcpy(&v, px, 2);
        out[0] = snorm16(v);
        break;
    }
    case VK_FORMAT_R16_UINT: {
        uint16_t v;
        std::memcpy(&v, px, 2);
        out[0] = float(v);
        break;
    }
    case VK_FORMAT_R16_SFLOAT: {
        uint16_t v;
        std::memcpy(&v, px, 2);
        out[0] = f16_to_f32(v);
        break;
    }
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SRGB:
        for (int i = 0; i < 4; ++i)
            out[i] = float(px[i]) / 255.0f;
        break;
    case VK_FORMAT_R8G8B8A8_SNORM:
        for (int i = 0; i < 4; ++i)
            out[i] = snorm8(int8_t(px[i]));
        break;
    case VK_FORMAT_R8G8B8A8_UINT:
        for (int i = 0; i < 4; ++i)
            out[i] = float(px[i]);
        break;
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_SRGB:
        out[0] = float(px[2]) / 255.0f;
        out[1] = float(px[1]) / 255.0f;
        out[2] = float(px[0]) / 255.0f;
        out[3] = float(px[3]) / 255.0f;
        break;
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: {
        uint32_t w;
        std::memcpy(&w, px, 4);
        out[0] = float(w & 0x3FFu) / 1023.0f;
        out[1] = float((w >> 10) & 0x3FFu) / 1023.0f;
        out[2] = float((w >> 20) & 0x3FFu) / 1023.0f;
        out[3] = float((w >> 30) & 0x3u) / 3.0f;
        break;
    }
    case VK_FORMAT_A2B10G10R10_UINT_PACK32: {
        uint32_t w;
        std::memcpy(&w, px, 4);
        out[0] = float(w & 0x3FFu);
        out[1] = float((w >> 10) & 0x3FFu);
        out[2] = float((w >> 20) & 0x3FFu);
        out[3] = float((w >> 30) & 0x3u);
        break;
    }
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32: {
        uint32_t w;
        std::memcpy(&w, px, 4);
        out[0] = ufloat_to_f32(w & 0x7FFu, 6);
        out[1] = ufloat_to_f32((w >> 11) & 0x7FFu, 6);
        out[2] = ufloat_to_f32((w >> 22) & 0x3FFu, 5);
        out[3] = 1.0f;
        break;
    }
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32: {
        uint32_t w;
        std::memcpy(&w, px, 4);
        const int exp = int((w >> 27) & 0x1Fu) - 15 - 9;
        const float scale = std::ldexp(1.0f, exp);
        out[0] = float(w & 0x1FFu) * scale;
        out[1] = float((w >> 9) & 0x1FFu) * scale;
        out[2] = float((w >> 18) & 0x1FFu) * scale;
        out[3] = 1.0f;
        break;
    }
    case VK_FORMAT_R16G16_UNORM: {
        uint16_t v[2];
        std::memcpy(v, px, 4);
        out[0] = float(v[0]) / 65535.0f;
        out[1] = float(v[1]) / 65535.0f;
        break;
    }
    case VK_FORMAT_R16G16_SNORM: {
        int16_t v[2];
        std::memcpy(v, px, 4);
        out[0] = snorm16(v[0]);
        out[1] = snorm16(v[1]);
        break;
    }
    case VK_FORMAT_R16G16_UINT: {
        uint16_t v[2];
        std::memcpy(v, px, 4);
        out[0] = float(v[0]);
        out[1] = float(v[1]);
        break;
    }
    case VK_FORMAT_R16G16_SFLOAT: {
        uint16_t v[2];
        std::memcpy(v, px, 4);
        out[0] = f16_to_f32(v[0]);
        out[1] = f16_to_f32(v[1]);
        break;
    }
    case VK_FORMAT_R32_SFLOAT:
        std::memcpy(&out[0], px, 4);
        break;
    case VK_FORMAT_R32_UINT: {
        uint32_t v;
        std::memcpy(&v, px, 4);
        out[0] = float(v);
        break;
    }
    case VK_FORMAT_R32_SINT: {
        int32_t v;
        std::memcpy(&v, px, 4);
        out[0] = float(v);
        break;
    }
    case VK_FORMAT_R16G16B16A16_SFLOAT: {
        uint16_t v[4];
        std::memcpy(v, px, 8);
        for (int i = 0; i < 4; ++i)
            out[i] = f16_to_f32(v[i]);
        break;
    }
    case VK_FORMAT_R16G16B16A16_UNORM: {
        uint16_t v[4];
        std::memcpy(v, px, 8);
        for (int i = 0; i < 4; ++i)
            out[i] = float(v[i]) / 65535.0f;
        break;
    }
    case VK_FORMAT_R16G16B16A16_SNORM: {
        int16_t v[4];
        std::memcpy(v, px, 8);
        for (int i = 0; i < 4; ++i)
            out[i] = snorm16(v[i]);
        break;
    }
    case VK_FORMAT_R16G16B16A16_UINT: {
        uint16_t v[4];
        std::memcpy(v, px, 8);
        for (int i = 0; i < 4; ++i)
            out[i] = float(v[i]);
        break;
    }
    case VK_FORMAT_R32G32_SFLOAT:
        std::memcpy(out, px, 8);
        break;
    case VK_FORMAT_R32G32_UINT: {
        uint32_t v[2];
        std::memcpy(v, px, 8);
        out[0] = float(v[0]);
        out[1] = float(v[1]);
        break;
    }
    case VK_FORMAT_R32G32B32A32_SFLOAT:
        std::memcpy(out, px, 16);
        break;
    case VK_FORMAT_R32G32B32A32_UINT: {
        uint32_t v[4];
        std::memcpy(v, px, 16);
        for (int i = 0; i < 4; ++i)
            out[i] = float(v[i]);
        break;
    }
    default:
        break;
    }
}

void FrameCapture::finish_recording(Recording& rec, uint32_t vk_queue, uint64_t vk_serial) {
    if (!rec.capture || !enabled_.load(std::memory_order_acquire))
        return;
    if (rec.capture->written.exchange(true, std::memory_order_acq_rel))
        return;
    std::lock_guard<std::mutex> lock(io_mutex_);
    if (!passes_file_ || !targets_file_)
        return;
    if (cfg_.survey && !rec.capture->survey_events.empty())
        write_survey_recording_locked(*rec.capture, vk_queue, vk_serial);

    const FrameCaptureSlice* previous_rows = nullptr;
    char rows_file[96]{};
    uint32_t total_override_fallbacks = 0;
    uint64_t fallback_frame = 0;
    for (FrameCaptureOp& op : rec.capture->ops) {
        PacketLaunch launch{};
        if (op.packet) {
            launch = read_packet_launch(op);
            if (!retire_packet_trace(op, launch.positive_work))
                continue;
        }
        const uint64_t seq = seq_.fetch_add(1, std::memory_order_relaxed);
        if (op.packet)
            write_dispatch_packet_locked(seq, rec, op, vk_queue, vk_serial, launch);
        std::string extra_ps;
        for (uint32_t i = 0; i < op.extra_ps_count; ++i) {
            char b[24];
            std::snprintf(b, sizeof b, i ? ",0x%016llx" : "0x%016llx",
                          static_cast<unsigned long long>(op.extra_ps_hash[i]));
            extra_ps += b;
        }
        std::string srvs_str;
        for (size_t i = 0; i < op.srvs.size(); ++i) {
            const auto& r = op.srvs[i];
            char b[96];
            std::snprintf(b, sizeof b, "%s[%u]#%llu@0x%llx(%ux%u,d%u)", i ? ";" : "", r.slot,
                          static_cast<unsigned long long>(r.image_id), static_cast<unsigned long long>(r.guest_va),
                          r.width, r.height, r.dxgi_format);
            srvs_str += b;
        }
        auto pipe_mode_name = [](CapturePipeMode m) noexcept -> const char* {
            switch (m) {
            case CapturePipeMode::Direct:
                return "direct";
            case CapturePipeMode::Pgo:
                return "pgo";
            case CapturePipeMode::GenericFallback:
                return "generic_fallback";
            case CapturePipeMode::Trace:
                return "trace";
            case CapturePipeMode::Generic:
            default:
                return "generic";
            }
        };
        const FrameCaptureExecMeta& em = op.exec_meta;
        const char* pmode_str = pipe_mode_name(em.pipe_mode);
        const bool ov_active = em.override_active;
        const uint32_t ov_fallbacks = em.direct_override_fallbacks;
        if (ov_fallbacks > 0) {
            total_override_fallbacks += ov_fallbacks;
            fallback_frame = op.frame;
        }
        std::fprintf(passes_file_,
                     "%llu\t%llu\t%u\t%llu\t%s\t%u\t0x%016llx\t0x%016llx\t0x%016llx\t0x%016llx\t%s\t"
                     "%u\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%zu\t%s\t%s\t%u\t%u\t%u\t%u\n",
                     static_cast<unsigned long long>(seq), static_cast<unsigned long long>(op.frame), vk_queue,
                     static_cast<unsigned long long>(vk_serial), kind_name(op.kind), op.draw_count,
                     static_cast<unsigned long long>(op.pso_hash), static_cast<unsigned long long>(op.stage_hash[0]),
                     static_cast<unsigned long long>(op.stage_hash[1]),
                     static_cast<unsigned long long>(op.stage_hash[2]), extra_ps.c_str(), op.dim[0], op.dim[1],
                     op.dim[2], op.wg[0], op.wg[1], op.wg[2], op.ext_w, op.ext_h, op.rtv_count, unsigned(op.has_dsv),
                     op.slices.size(), srvs_str.c_str(), pmode_str, unsigned(ov_active), ov_fallbacks,
                     unsigned(em.batched_disabled), unsigned(em.barriers_forced_conservative));

        for (const auto& src : op.sources) {
            const Image& img = *src.image;
            const std::string base = cfg_.dir + "/source_" + std::to_string(img.image_id);
            if (src.gpu.map)
                write_raw_file(src.gpu, base + ".gpu");
            if (FILE* f = std::fopen((base + ".xg").c_str(), "wb")) {
                std::fwrite(&img.xg_desc, sizeof img.xg_desc, 1, f);
                std::fclose(f);
            }
            if (!src.guest.empty()) {
                if (FILE* f = std::fopen((base + ".guest").c_str(), "wb")) {
                    std::fwrite(src.guest.data(), 1, src.guest.size(), f);
                    std::fclose(f);
                }
            }
        }
        for (const FrameCaptureOp::BufferDump& d : op.focus_buffers) {
            char name[64];
            std::snprintf(name, sizeof name, "/buf_%05llu_%05u.bin", static_cast<unsigned long long>(seq), d.slot);
            if (FILE* f = std::fopen((cfg_.dir + name).c_str(), "wb")) {
                std::fwrite(d.bytes.data(), 1, d.bytes.size(), f);
                std::fclose(f);
            }
        }
        if (!op.focus_inputs_text.empty() || !op.gpu_dumps.empty()) {
            char name[96];
            std::snprintf(name, sizeof name, "/inputs_%05llu.txt", static_cast<unsigned long long>(seq));
            if (FILE* f = std::fopen((cfg_.dir + name).c_str(), "w")) {
                std::fwrite(op.focus_inputs_text.data(), 1, op.focus_inputs_text.size(), f);
                if (!op.gpu_dumps.empty())
                    std::fprintf(f, "recording=%u list_op=%u\n", rec.diag_rec_id, op.list_op);
                for (const auto& d : op.gpu_dumps) {
                    const auto file = "cull_" + std::to_string(seq) + "_" + d.name + ".bin";
                    const char* result = "NO_READBACK";
                    if (d.bytes > cfg_.max_staging_bytes)
                        result = "OVER_BUDGET";
                    else if (d.after_dispatch && !d.source)
                        result = "NO_BACKING";
                    uint64_t size = d.staging.bytes;
                    if (d.packed_refs && d.staging.map) {
                        size = uint64_t(*static_cast<const uint32_t*>(d.staging.map)) * 4;
                        if (size < 4 * sizeof(uint32_t) || size > d.staging.bytes) {
                            size = 0;
                            result = "INVALID_HEADER";
                        }
                    }
                    if (d.staging.map && size) {
                        result = "WRITE_FAILED";
                        if (FILE* bin = std::fopen((cfg_.dir + "/" + file).c_str(), "wb")) {
                            const bool wrote = std::fwrite(d.staging.map, 1, size, bin) == size;
                            if (std::fclose(bin) == 0 && wrote)
                                result = file.c_str();
                        }
                    }
                    std::fprintf(f, "%s guest=0x%llx device=0x%llx offset=0x%llx bytes=%llu file=%s\n", d.name.c_str(),
                                 static_cast<unsigned long long>(d.guest), static_cast<unsigned long long>(d.device),
                                 static_cast<unsigned long long>(d.offset),
                                 static_cast<unsigned long long>(d.bytes ? d.bytes : size), result);
                }
                std::fclose(f);
            }
        }

        for (const FrameCaptureSlice& s : op.slices) {
            if (cfg_.row_step) {
                // Most draws leave these rows intact. Keep one raw file for identical consecutive samples in
                // this recording; every draw still has its own row and shader identity in passes.tsv.
                if (s.map && (!previous_rows || previous_rows->bytes != s.bytes ||
                              std::memcmp(previous_rows->map, s.map, s.bytes) != 0)) {
                    std::snprintf(rows_file, sizeof rows_file, "raw_%05llu_rtv%u.raw",
                                  static_cast<unsigned long long>(seq), s.slot);
                    write_raw_file(s, cfg_.dir + "/" + rows_file);
                    previous_rows = &s;
                }
                std::fprintf(targets_file_, "%llu\t%u\t%llu\t%d\t%u\t%u\t%u\t%s\n",
                             static_cast<unsigned long long>(seq), s.slot, static_cast<unsigned long long>(s.image_id),
                             int(s.vk_format), s.width, s.height, cfg_.row_step, s.map ? rows_file : "SKIP_BUDGET");
                continue;
            }
            if (s.buffer == VK_NULL_HANDLE || !s.map) {
                std::fprintf(targets_file_,
                             "%llu\t%llu\t%u\t%llu\t%s\t%s\t%u\t%llu\t0x%llx\t%u\t%d\t%u\t%u\t%u\t%u\t"
                             "0x%016llx\t0x%016llx\t0x%016llx\tSKIP_BUDGET\n",
                             static_cast<unsigned long long>(seq), static_cast<unsigned long long>(op.frame), vk_queue,
                             static_cast<unsigned long long>(vk_serial), kind_name(op.kind), role_name(s.role), s.slot,
                             static_cast<unsigned long long>(s.image_id), static_cast<unsigned long long>(s.guest_va),
                             s.dxgi_format, int(s.vk_format), s.width, s.height, s.mip, s.layer,
                             static_cast<unsigned long long>(op.pso_hash),
                             static_cast<unsigned long long>(op.stage_hash[0]),
                             static_cast<unsigned long long>(op.stage_hash[1]));
                continue;
            }
            char ppm_rel[96];
            std::snprintf(ppm_rel, sizeof ppm_rel, "img_%05llu_%s%u.ppm", static_cast<unsigned long long>(seq),
                          role_name(s.role), s.slot);
            ImageStats st{};
            analyze_and_write_ppm(s, st, cfg_.dir + "/" + ppm_rel);

            const float max_rgb = std::max({st.max_v[0], st.max_v[1], st.max_v[2]});
            const bool is_int = is_integer_format(s.vk_format);
            const bool extreme = st.nan_cnt > 0 || st.inf_cnt > 0 || st.blue_spike_cnt >= 100 ||
                                 st.chroma_spike_cnt >= 100 || st.fp16_sat_cnt > 0 || (!is_int && max_rgb > 50.0f);
            bool do_raw = false;
            if (cfg_.raw_mode == 1 || op.focus_match)
                do_raw = true;
            else if (cfg_.raw_mode == 0 && extreme && raw_dumps_written_.load(std::memory_order_relaxed) < 24u)
                do_raw = true;
            std::string raw_rel = "-";
            if (do_raw) {
                char rname[96];
                std::snprintf(rname, sizeof rname, "raw_%05llu_%s%u.raw", static_cast<unsigned long long>(seq),
                              role_name(s.role), s.slot);
                raw_rel = rname;
                write_raw_file(s, cfg_.dir + "/" + raw_rel);
                raw_dumps_written_.fetch_add(1, std::memory_order_relaxed);
            }
            const double inv = st.finite_cnt ? 1.0 / double(st.finite_cnt) : 0.0;
            std::fprintf(
                targets_file_,
                "%llu\t%llu\t%u\t%llu\t%s\t%s\t%u\t%llu\t0x%llx\t%u\t%d\t%u\t%u\t%u\t%u\t"
                "0x%016llx\t0x%016llx\t0x%016llx\t"
                "%.4g\t%.4g\t%.4g\t%.4g\t%.4g\t%.4g\t%.4g\t%.4g\t%.4g\t"
                "%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t"
                "%u\t%u\t%.4g\t%.4g\t%.4g\t%.4g\t%s\t%s\t%d\t%d\t%d\t%u,%u,%u,%u\n",
                static_cast<unsigned long long>(seq), static_cast<unsigned long long>(op.frame), vk_queue,
                static_cast<unsigned long long>(vk_serial), kind_name(op.kind), role_name(s.role), s.slot,
                static_cast<unsigned long long>(s.image_id), static_cast<unsigned long long>(s.guest_va), s.dxgi_format,
                int(s.vk_format), s.width, s.height, s.mip, s.layer, static_cast<unsigned long long>(op.pso_hash),
                static_cast<unsigned long long>(op.stage_hash[0]), static_cast<unsigned long long>(op.stage_hash[1]),
                st.finite_cnt ? st.min_v[0] : 0.0f, st.finite_cnt ? st.min_v[1] : 0.0f,
                st.finite_cnt ? st.min_v[2] : 0.0f, st.finite_cnt ? st.max_v[0] : 0.0f,
                st.finite_cnt ? st.max_v[1] : 0.0f, st.finite_cnt ? st.max_v[2] : 0.0f, st.sum_v[0] * inv,
                st.sum_v[1] * inv, st.sum_v[2] * inv, static_cast<unsigned long long>(st.nan_cnt),
                static_cast<unsigned long long>(st.inf_cnt), static_cast<unsigned long long>(st.neg_cnt),
                static_cast<unsigned long long>(st.gt10_cnt), static_cast<unsigned long long>(st.gt100_cnt),
                static_cast<unsigned long long>(st.gt1000_cnt), static_cast<unsigned long long>(st.blue_spike_cnt),
                st.peak_x, st.peak_y, st.peak_rgba[0], st.peak_rgba[1], st.peak_rgba[2], st.peak_rgba[3], ppm_rel,
                raw_rel.c_str(), s.patch_x, s.patch_y, int(s.view_vk_format), s.view_swizzle[0], s.view_swizzle[1],
                s.view_swizzle[2], s.view_swizzle[3]);
        }
    }
    std::fflush(passes_file_);
    std::fflush(targets_file_);
    if (total_override_fallbacks > 0) {
        DIAG_ALWAYS(gfx_capture_status, "phase=direct_override_fallback frame=%llu count=%u",
                    static_cast<unsigned long long>(fallback_frame), total_override_fallbacks);
    }
}

} // namespace host::gfx
