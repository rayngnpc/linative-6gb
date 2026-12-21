#include "gfx/gfx_auditor.h"

#include "diag/diag.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>

namespace host::gfx {

namespace {

const std::array<uint32_t, 256>& crc32_table() noexcept {
    static const std::array<uint32_t, 256> kTable = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b)
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            t[i] = c;
        }
        return t;
    }();
    return kTable;
}

bool ensure_directory(const std::string& dir, int* out_err = nullptr) {
    if (out_err)
        *out_err = 0;
    if (dir.empty())
        return false;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    const int create_err = ec.value();
    std::error_code stat_ec;
    if (std::filesystem::is_directory(dir, stat_ec))
        return true;
    if (out_err)
        *out_err = create_err ? create_err : stat_ec.value();
    return false;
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

uint64_t mix_hash(uint64_t a, uint64_t b) noexcept {
    uint64_t h = a ^ (b * 0x9e3779b97f4a7c15ull);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebull;
    return h ^ (h >> 31);
}

bool is_upgrade_pending_ranks(uint8_t resident, uint8_t requested, uint8_t cap) noexcept {
    if (requested <= resident)
        return false;
    if (cap != 0 && resident >= cap)
        return false;
    return true;
}

} // namespace

const char* detile_source_kind_name(DetileSourceKind kind) noexcept {
    switch (kind) {
    case DetileSourceKind::Unknown:
        return "unknown";
    case DetileSourceKind::HostSnap:
        return "host_snap";
    case DetileSourceKind::HostChunk:
        return "host_chunk";
    case DetileSourceKind::Op2Ring:
        return "op2_ring";
    case DetileSourceKind::Mirror:
        return "mirror";
    case DetileSourceKind::Zero:
        return "zero";
    }
    return "unknown";
}

uint32_t crc32_bytes(const void* data, size_t bytes) noexcept {
    if (!data || !bytes)
        return 0u;
    const auto& tbl = crc32_table();
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < bytes; ++i)
        crc = tbl[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
    return crc ^ 0xFFFFFFFFu;
}

bool bytes_all_zero(const void* data, size_t bytes) noexcept {
    if (!data || !bytes)
        return false;
    const auto* p = static_cast<const uint8_t*>(data);
    size_t i = 0;
    uint64_t w = 0;
    for (; i + 8 <= bytes; i += 8) {
        std::memcpy(&w, p + i, 8);
        if (w != 0u)
            return false;
    }
    for (; i < bytes; ++i)
        if (p[i] != 0u)
            return false;
    return true;
}

bool is_float_health_format(VkFormat fmt) noexcept {
    switch (fmt) {
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R32G32B32A32_SFLOAT:
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
        return true;
    default:
        return false;
    }
}

uint32_t frame_health_format_bpp(VkFormat fmt) noexcept {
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

FrameHealthReport analyze_frame_health(VkFormat fmt, uint32_t width, uint32_t height, const void* pixels, size_t bytes,
                                       uint64_t magenta_threshold) noexcept {
    FrameHealthReport rep{};
    const uint32_t bpp = frame_health_format_bpp(fmt);
    if (!pixels || !width || !height || !bpp)
        return rep;
    const uint64_t total_px = uint64_t(width) * uint64_t(height);
    const uint64_t avail_px = bytes / bpp;
    const uint64_t n = std::min(total_px, avail_px);
    if (n == 0)
        return rep;

    rep.pixels_checked = n;
    const auto* p = static_cast<const uint8_t*>(pixels);

    const bool is_bgra8 = fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_SRGB;
    const bool is_rgba8 = fmt == VK_FORMAT_R8G8B8A8_UNORM || fmt == VK_FORMAT_R8G8B8A8_SRGB ||
                          fmt == VK_FORMAT_A8B8G8R8_UNORM_PACK32 || fmt == VK_FORMAT_A8B8G8R8_SRGB_PACK32;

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
            const uint8_t a = px[3];
            if (r < min_r)
                min_r = r;
            if (r > max_r)
                max_r = r;
            if (g < min_g)
                min_g = g;
            if (g > max_g)
                max_g = g;
            if (b < min_b)
                min_b = b;
            if (b > max_b)
                max_b = b;
            // Sampler slot 0 clamps to opaque magenta {1.0, 0.0, 1.0, 1.0} (linear & sRGB both map to 255, 0, 255,
            // 255).
            if (r >= 254u && g <= 1u && b >= 254u && a >= 254u)
                ++magenta;
        }
        rep.magenta_sampler0_pixels = magenta;
        if (n >= 4 && min_r == max_r && min_g == max_g && min_b == max_b) {
            rep.is_uniform = true;
            rep.is_all_black = (min_r == 0u && min_g == 0u && min_b == 0u);
            rep.uniform_rgb[0] = float(min_r) / 255.0f;
            rep.uniform_rgb[1] = float(min_g) / 255.0f;
            rep.uniform_rgb[2] = float(min_b) / 255.0f;
        }
    } else if (fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32 || fmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32) {
        const bool swap_rb = fmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32;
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
            const uint32_t a = (w >> 30) & 0x3u;
            const uint32_t r = swap_rb ? c2 : c0;
            const uint32_t b = swap_rb ? c0 : c2;
            min_r = std::min(min_r, r);
            max_r = std::max(max_r, r);
            min_g = std::min(min_g, g);
            max_g = std::max(max_g, g);
            min_b = std::min(min_b, b);
            max_b = std::max(max_b, b);
            if (r >= 1021u && g <= 2u && b >= 1021u && a == 3u)
                ++magenta;
        }
        rep.magenta_sampler0_pixels = magenta;
        if (n >= 4 && min_r == max_r && min_g == max_g && min_b == max_b) {
            rep.is_uniform = true;
            rep.is_all_black = (min_r == 0u && min_g == 0u && min_b == 0u);
            rep.uniform_rgb[0] = float(min_r) / 1023.0f;
            rep.uniform_rgb[1] = float(min_g) / 1023.0f;
            rep.uniform_rgb[2] = float(min_b) / 1023.0f;
        }
    } else {
        float min_r = std::numeric_limits<float>::infinity();
        float max_r = -std::numeric_limits<float>::infinity();
        float min_g = std::numeric_limits<float>::infinity();
        float max_g = -std::numeric_limits<float>::infinity();
        float min_b = std::numeric_limits<float>::infinity();
        float max_b = -std::numeric_limits<float>::infinity();
        uint64_t nan_inf = 0;
        uint64_t magenta = 0;
        uint64_t finite_px = 0;

        for (uint64_t i = 0; i < n; ++i) {
            float r = 0.0f, g = 0.0f, b = 0.0f, a = 1.0f;
            if (fmt == VK_FORMAT_R16G16B16A16_SFLOAT) {
                uint16_t h[4]{};
                std::memcpy(h, p + i * 8u, 8);
                r = f16_to_f32(h[0]);
                g = f16_to_f32(h[1]);
                b = f16_to_f32(h[2]);
                a = f16_to_f32(h[3]);
            } else if (fmt == VK_FORMAT_R32G32B32A32_SFLOAT) {
                float f[4]{};
                std::memcpy(f, p + i * 16u, 16);
                r = f[0];
                g = f[1];
                b = f[2];
                a = f[3];
            } else if (fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32) {
                uint32_t w = 0;
                std::memcpy(&w, p + i * 4u, 4);
                r = ufloat_to_f32(w & 0x7ffu, 6u);
                g = ufloat_to_f32((w >> 11) & 0x7ffu, 6u);
                b = ufloat_to_f32((w >> 22) & 0x3ffu, 5u);
                a = 1.0f;
            }
            if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b) || !std::isfinite(a)) {
                ++nan_inf;
                continue;
            }
            ++finite_px;
            min_r = std::min(min_r, r);
            max_r = std::max(max_r, r);
            min_g = std::min(min_g, g);
            max_g = std::max(max_g, g);
            min_b = std::min(min_b, b);
            max_b = std::max(max_b, b);
            if (std::fabs(r - 1.0f) <= 1e-2f && std::fabs(g) <= 1e-2f && std::fabs(b - 1.0f) <= 1e-2f &&
                std::fabs(a - 1.0f) <= 1e-2f) {
                ++magenta;
            }
        }
        rep.nan_inf_pixels = nan_inf;
        rep.magenta_sampler0_pixels = magenta;
        if (n >= 4 && finite_px == n && (max_r - min_r) <= 1e-4f && (max_g - min_g) <= 1e-4f &&
            (max_b - min_b) <= 1e-4f) {
            rep.is_uniform = true;
            rep.is_all_black = (std::fabs(min_r) <= 1e-4f && std::fabs(min_g) <= 1e-4f && std::fabs(min_b) <= 1e-4f);
            rep.uniform_rgb[0] = min_r;
            rep.uniform_rgb[1] = min_g;
            rep.uniform_rgb[2] = min_b;
        }
    }

    const uint64_t mag_min = std::max<uint64_t>(1u, magenta_threshold);
    rep.anomaly = rep.nan_inf_pixels > 0 || rep.magenta_sampler0_pixels >= mag_min || rep.is_uniform;
    return rep;
}

GfxAuditor& GfxAuditor::instance() noexcept {
    static GfxAuditor g;
    return g;
}

void GfxAuditor::update_flags_locked() noexcept {
    uint32_t f = 0;
    const bool has_tex_dump = !dump_textures_spec_.empty();
    if (has_tex_dump)
        f |= kFlagDumpTextures | kFlagAuditTextures;
    if (cfg_.audit_textures)
        f |= kFlagAuditTextures;
    if (mip_stall_auto_enabled_ && !cfg_.audit_textures_explicit)
        f |= kFlagAuditMipStall;
    if (cfg_.check_frame_health)
        f |= kFlagCheckFrameHealth;
    if (!dump_frames_at_spec_.empty())
        f |= kFlagDumpFramesAt;
    flags_.store(f, std::memory_order_release);
}

void GfxAuditor::configure(const GfxAuditorConfig& cfg) {
    std::string bad_tex_spec;
    std::string bad_at_spec;
    {
        std::lock_guard<std::mutex> lk(mu_);
        cfg_ = cfg;
        if (cfg_.mip_stall_presents == 0)
            cfg_.mip_stall_presents = 120;
        if (cfg_.check_frame_health_every == 0)
            cfg_.check_frame_health_every = 30;
        if (cfg_.magenta_pixel_threshold == 0)
            cfg_.magenta_pixel_threshold = 1;

        dump_textures_spec_ = {};
        if (!cfg_.dump_textures_frame_spec.empty()) {
            if (!dump_textures_spec_.parse(cfg_.dump_textures_frame_spec.c_str())) {
                bad_tex_spec = cfg_.dump_textures_frame_spec;
                dump_textures_spec_ = {};
            }
        }

        dump_frames_at_spec_ = {};
        if (!cfg_.dump_frames_at_spec.empty()) {
            if (!dump_frames_at_spec_.parse(cfg_.dump_frames_at_spec.c_str())) {
                bad_at_spec = cfg_.dump_frames_at_spec;
                dump_frames_at_spec_ = {};
            }
        }

        dumped_presents_.clear();
        missing_tex_dir_warned_ = false;
        mip_stall_auto_enabled_ = false;
        start_time_ = now_locked();
        summary_reported_.store(false, std::memory_order_release);
        update_flags_locked();
    }
    // Emit configuration warnings strictly off-lock (`mu_` stays a pure leaf mutex).
    if (!bad_tex_spec.empty())
        DIAG(gfx_audit_config, "var=GFX_DUMP_TEXTURES_FRAME value=%s why=invalid_spec", bad_tex_spec.c_str());
    if (!bad_at_spec.empty())
        DIAG(gfx_audit_config, "var=GFX_DUMP_FRAMES_AT value=%s why=invalid_spec", bad_at_spec.c_str());
}

void GfxAuditor::configure_for_checking_mode(bool checking_mode) {
    std::lock_guard<std::mutex> lk(mu_);
    mip_stall_auto_enabled_ = checking_mode && !cfg_.audit_textures_explicit;
    update_flags_locked();
}

GfxAuditorConfig GfxAuditor::config() const {
    std::lock_guard<std::mutex> lk(mu_);
    return cfg_;
}

void GfxAuditor::set_clock_for_test(ClockFn fn) {
    std::lock_guard<std::mutex> lk(mu_);
    clock_fn_ = std::move(fn);
}

std::chrono::steady_clock::time_point GfxAuditor::now_locked() const noexcept {
    if (clock_fn_)
        return clock_fn_();
    return std::chrono::steady_clock::now();
}

void GfxAuditor::reset() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_ = {};
    clock_fn_ = {};
    dump_textures_spec_ = {};
    dump_frames_at_spec_ = {};
    start_time_ = std::chrono::steady_clock::now();
    textures_.clear();
    va_to_ids_.clear();
    va_residency_.clear();
    dumped_presents_.clear();
    logged_keys_.clear();
    missing_tex_dir_warned_ = false;
    mip_stall_auto_enabled_ = false;
    logged_count_.store(0, std::memory_order_relaxed);
    current_present_.store(0, std::memory_order_relaxed);
    pending_upgrades_.store(0, std::memory_order_relaxed);
    stalled_mip_upgrades_.store(0, std::memory_order_relaxed);
    null_tsharp_binds_.store(0, std::memory_order_relaxed);
    sampler0_binds_.store(0, std::memory_order_relaxed);
    source_first_page_zero_.store(0, std::memory_order_relaxed);
    frame_health_checked_.store(0, std::memory_order_relaxed);
    frame_health_nan_inf_frames_.store(0, std::memory_order_relaxed);
    frame_health_nan_inf_pixels_.store(0, std::memory_order_relaxed);
    frame_health_magenta_frames_.store(0, std::memory_order_relaxed);
    frame_health_magenta_pixels_.store(0, std::memory_order_relaxed);
    frame_health_uniform_frames_.store(0, std::memory_order_relaxed);
    texture_dumps_.store(0, std::memory_order_relaxed);
    presents_observed_.store(0, std::memory_order_relaxed);
    summary_reported_.store(false, std::memory_order_release);
    flags_.store(0, std::memory_order_release);
}

void GfxAuditor::log_unique(uint64_t key, const char* fmt, ...) noexcept {
    // Relaxed atomic fast-path cap check before ever touching `mu_`.
    if (logged_count_.load(std::memory_order_relaxed) >= kMaxUniqueLogs)
        return;
    bool emit = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (logged_keys_.size() < kMaxUniqueLogs && logged_keys_.insert(key).second) {
            logged_count_.store(uint32_t(logged_keys_.size()), std::memory_order_relaxed);
            emit = true;
        }
    }
    if (!emit)
        return;
    char msg[512];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    DIAG(gfx_audit_anomaly, "kind=texture detail=%s", msg);
}

void GfxAuditor::reindex_va_locked(uint64_t image_id, uint64_t old_va, uint64_t new_va) {
    if (old_va == new_va)
        return;
    if (old_va != 0) {
        auto it = va_to_ids_.find(old_va);
        if (it != va_to_ids_.end()) {
            auto& v = it->second;
            v.erase(std::remove(v.begin(), v.end(), image_id), v.end());
            if (v.empty())
                va_to_ids_.erase(it);
        }
    }
    if (new_va != 0) {
        auto& v = va_to_ids_[new_va];
        if (std::find(v.begin(), v.end(), image_id) == v.end())
            v.push_back(image_id);
    }
}

void GfxAuditor::apply_residency_to_entry_locked(TrackedTexture& e, uint8_t completed_rank, uint8_t cap_rank,
                                                 uint8_t requested_rank, uint64_t now_present,
                                                 std::chrono::steady_clock::time_point now_time,
                                                 bool from_guest_residency) {
    const bool was_pending = e.upgrade_req_present != 0;
    if (from_guest_residency)
        e.has_guest_residency = true;
    e.resident_rank = completed_rank;
    if (cap_rank != 0)
        e.cap_rank = cap_rank;
    const uint8_t eff_req =
        requested_rank != 0 ? requested_rank : (e.cap_rank > completed_rank ? e.cap_rank : completed_rank);
    e.requested_rank = from_guest_residency ? eff_req : std::max(e.requested_rank, eff_req);
    if (e.cap_rank != 0 && e.requested_rank > e.cap_rank)
        e.requested_rank = e.cap_rank;

    if (is_upgrade_pending_ranks(e.resident_rank, e.requested_rank, e.cap_rank)) {
        if (e.upgrade_req_present == 0) {
            e.upgrade_req_present = now_present ? now_present : 1u;
            e.upgrade_req_time = now_time;
            e.stall_counted = false;
        }
    } else {
        e.upgrade_req_present = 0;
        e.upgrade_req_time = {};
        e.stall_counted = false;
    }

    const bool is_pending = e.upgrade_req_present != 0;
    if (!was_pending && is_pending)
        pending_upgrades_.fetch_add(1, std::memory_order_relaxed);
    else if (was_pending && !is_pending)
        pending_upgrades_.fetch_sub(1, std::memory_order_relaxed);
}

GfxAuditor::TrackedTexture& GfxAuditor::upsert_locked(const TextureInfo& info) {
    auto [it, inserted] = textures_.try_emplace(info.image_id);
    TrackedTexture& e = it->second;
    const uint64_t old_va = e.gpu_va;
    e.image_id = info.image_id;
    if (info.gpu_va != 0)
        e.gpu_va = info.gpu_va;
    if (info.guest_bytes != 0)
        e.guest_bytes = info.guest_bytes;
    if (info.width != 0)
        e.width = info.width;
    if (info.height != 0)
        e.height = info.height;
    if (info.mips != 0)
        e.mips = info.mips;
    e.first_mip = info.first_mip;
    const uint32_t total = info.total_mips ? info.total_mips : (info.first_mip + info.mips);
    if (total != 0)
        e.total_mips = total;
    if (info.dxgi_fmt != 0)
        e.dxgi_fmt = info.dxgi_fmt;
    e.streamed = e.streamed || info.streamed;

    const uint8_t derived_res = uint8_t(std::min<uint32_t>(255u, e.mips));
    const uint8_t derived_cap = uint8_t(std::min<uint32_t>(255u, e.total_mips));
    if (inserted) {
        e.resident_rank = derived_res;
        e.cap_rank = derived_cap;
        e.requested_rank = derived_res;
    } else if (!e.has_guest_residency) {
        if (derived_cap > e.cap_rank)
            e.cap_rank = derived_cap;
        if (derived_res > e.resident_rank && e.gpu_va != 0 && !va_residency_.contains(e.gpu_va)) {
            const bool was_pending = e.upgrade_req_present != 0;
            e.resident_rank = derived_res;
            if (!is_upgrade_pending_ranks(e.resident_rank, e.requested_rank, e.cap_rank)) {
                e.upgrade_req_present = 0;
                e.stall_counted = false;
                if (was_pending)
                    pending_upgrades_.fetch_sub(1, std::memory_order_relaxed);
            }
        }
    }

    if (e.gpu_va != old_va) {
        reindex_va_locked(e.image_id, old_va, e.gpu_va);
        if (e.gpu_va != 0) {
            if (auto rit = va_residency_.find(e.gpu_va); rit != va_residency_.end()) {
                const uint64_t now_p = current_present_.load(std::memory_order_relaxed);
                const uint64_t inherited_req_p =
                    rit->second.upgrade_req_present ? rit->second.upgrade_req_present : now_p;
                const auto inherited_req_t =
                    rit->second.upgrade_req_present ? rit->second.upgrade_req_time : now_locked();
                const bool inherited_stalled = rit->second.stall_counted;
                if (rit->second.upgrade_req_present != 0) {
                    rit->second.upgrade_req_present = 0;
                    rit->second.upgrade_req_time = {};
                    rit->second.stall_counted = false;
                    pending_upgrades_.fetch_sub(1, std::memory_order_relaxed);
                }
                apply_residency_to_entry_locked(e, rit->second.completed_rank, rit->second.cap_rank,
                                                rit->second.requested_rank, inherited_req_p, inherited_req_t,
                                                /*from_guest_residency=*/true);
                if (inherited_stalled && e.upgrade_req_present != 0)
                    e.stall_counted = true;
            }
        }
    }
    return e;
}

void GfxAuditor::on_image_created(const TextureInfo& info) {
    if (!audit_textures_enabled() || !info.image_id)
        return;
    std::lock_guard<std::mutex> lk(mu_);
    (void)upsert_locked(info);
}

void GfxAuditor::on_image_view(const TextureInfo& info, bool req_ranged, uint32_t req_most_mip, bool empty_mip_range) {
    if (!mip_stall_audit_enabled() || !info.image_id)
        return;
    const bool wants_finer = empty_mip_range || (req_ranged && req_most_mip < info.first_mip);
    if (!audit_textures_enabled() && (!wants_finer || !info.gpu_va))
        return;
    std::lock_guard<std::mutex> lk(mu_);
    TrackedTexture& e = upsert_locked(info);
    if (!e.gpu_va)
        return;
    const uint32_t total = e.total_mips ? e.total_mips : (e.first_mip + e.mips);
    if (!total)
        return;
    if (!(empty_mip_range || (req_ranged && req_most_mip < e.first_mip)))
        return;
    const uint8_t cap = (e.has_guest_residency && e.cap_rank) ? e.cap_rank : uint8_t(std::min<uint32_t>(255u, total));
    const uint32_t target_mip = req_ranged ? std::min(req_most_mip, total - 1u) : 0u;
    const uint8_t req_rank = uint8_t(std::min<uint32_t>(255u, total - target_mip));
    const uint64_t now_p = current_present_.load(std::memory_order_relaxed);
    apply_residency_to_entry_locked(e, e.resident_rank, cap, req_rank, now_p, now_locked(),
                                    /*from_guest_residency=*/false);
}

void GfxAuditor::on_bindless_slot(const TextureInfo& info, uint32_t slot) {
    if (!audit_textures_enabled() || !info.image_id || !slot)
        return;
    std::lock_guard<std::mutex> lk(mu_);
    TrackedTexture& e = upsert_locked(info);
    auto it = std::lower_bound(e.bindless_slots.begin(), e.bindless_slots.end(), slot);
    if (it == e.bindless_slots.end() || *it != slot)
        e.bindless_slots.insert(it, slot);
}

void GfxAuditor::on_bindless_rebind(uint32_t slot, uint64_t old_image_id, const TextureInfo& new_info,
                                    bool preserve_old_timer) {
    if (!mip_stall_audit_enabled() || !slot)
        return;
    const bool full_audit = audit_textures_enabled();
    std::lock_guard<std::mutex> lk(mu_);
    uint8_t carry_req = 0;
    uint8_t carry_cap = 0;
    uint64_t carry_req_present = 0;
    bool carry_stalled = false;
    std::chrono::steady_clock::time_point carry_req_time{};
    if (old_image_id) {
        if (auto oit = textures_.find(old_image_id); oit != textures_.end()) {
            TrackedTexture& old_e = oit->second;
            old_e.bindless_slots.erase(std::remove(old_e.bindless_slots.begin(), old_e.bindless_slots.end(), slot),
                                       old_e.bindless_slots.end());
            if (!preserve_old_timer && old_e.upgrade_req_present != 0) {
                carry_req = old_e.requested_rank;
                carry_cap = old_e.cap_rank;
                carry_req_present = old_e.upgrade_req_present;
                carry_stalled = old_e.stall_counted;
                carry_req_time = old_e.upgrade_req_time;
                old_e.upgrade_req_present = 0;
                old_e.upgrade_req_time = {};
                old_e.stall_counted = false;
                pending_upgrades_.fetch_sub(1, std::memory_order_relaxed);
            }
        }
    }
    if (!full_audit && carry_req == 0)
        return;
    if (new_info.image_id) {
        if (!full_audit) {
            const uint8_t new_res = uint8_t(std::min<uint32_t>(255u, new_info.mips));
            const uint32_t total = new_info.total_mips ? new_info.total_mips : (new_info.first_mip + new_info.mips);
            const uint8_t eff_cap = carry_cap ? carry_cap : uint8_t(std::min<uint32_t>(255u, total));
            if (!is_upgrade_pending_ranks(new_res, carry_req, eff_cap))
                return;
        }
        TrackedTexture& ne = upsert_locked(new_info);
        if (full_audit) {
            auto it = std::lower_bound(ne.bindless_slots.begin(), ne.bindless_slots.end(), slot);
            if (it == ne.bindless_slots.end() || *it != slot)
                ne.bindless_slots.insert(it, slot);
        }
        if (carry_req > 0) {
            const uint8_t new_res = uint8_t(std::min<uint32_t>(255u, ne.mips));
            apply_residency_to_entry_locked(ne, new_res, carry_cap ? carry_cap : ne.cap_rank, carry_req,
                                            carry_req_present, carry_req_time, /*from_guest_residency=*/false);
            if (ne.upgrade_req_present != 0) {
                if (carry_req_present != 0 && carry_req_present < ne.upgrade_req_present) {
                    ne.upgrade_req_present = carry_req_present;
                    ne.upgrade_req_time = carry_req_time;
                }
                if (carry_stalled)
                    ne.stall_counted = true;
            }
        }
    }
}

void GfxAuditor::on_bindless_release(uint64_t image_id, uint32_t slot) {
    if (!audit_textures_enabled() || !image_id || !slot)
        return;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = textures_.find(image_id);
    if (it == textures_.end())
        return;
    auto& slots = it->second.bindless_slots;
    slots.erase(std::remove(slots.begin(), slots.end(), slot), slots.end());
}

void GfxAuditor::on_image_destroyed(uint64_t image_id) {
    if (!mip_stall_audit_enabled() || !image_id)
        return;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = textures_.find(image_id);
    if (it == textures_.end())
        return;
    if (it->second.upgrade_req_present != 0)
        pending_upgrades_.fetch_sub(1, std::memory_order_relaxed);
    reindex_va_locked(image_id, it->second.gpu_va, 0);
    textures_.erase(it);
}

void GfxAuditor::on_mip_residency(uint64_t old_gpu_va, uint64_t res_gpu_va, uint64_t res_bytes, uint8_t completed_rank,
                                  uint8_t cap_rank, uint8_t requested_rank) {
    (void)res_bytes;
    if (!mip_stall_audit_enabled() || (!res_gpu_va && !old_gpu_va))
        return;
    const uint64_t now_p = current_present_.load(std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(mu_);
    // If residency swapped from old_gpu_va to res_gpu_va, clear any pending stall on the superseded old VA.
    if (old_gpu_va && old_gpu_va != res_gpu_va) {
        if (auto oit = va_residency_.find(old_gpu_va); oit != va_residency_.end()) {
            if (oit->second.upgrade_req_present != 0)
                pending_upgrades_.fetch_sub(1, std::memory_order_relaxed);
            va_residency_.erase(oit);
        }
        if (auto vit = va_to_ids_.find(old_gpu_va); vit != va_to_ids_.end()) {
            for (uint64_t id : vit->second) {
                if (auto tit = textures_.find(id); tit != textures_.end() && tit->second.upgrade_req_present != 0) {
                    tit->second.upgrade_req_present = 0;
                    tit->second.stall_counted = false;
                    pending_upgrades_.fetch_sub(1, std::memory_order_relaxed);
                }
            }
        }
    }
    const uint64_t target_va = res_gpu_va ? res_gpu_va : old_gpu_va;
    const uint8_t eff_req =
        requested_rank != 0 ? requested_rank : (cap_rank > completed_rank ? cap_rank : completed_rank);

    // Update any currently tracked textures at target_va.
    const auto now_t = now_locked();
    bool matched_tracked = false;
    if (auto vit = va_to_ids_.find(target_va); vit != va_to_ids_.end() && !vit->second.empty()) {
        for (uint64_t id : vit->second) {
            if (auto tit = textures_.find(id); tit != textures_.end()) {
                apply_residency_to_entry_locked(tit->second, completed_rank, cap_rank, eff_req, now_p, now_t,
                                                /*from_guest_residency=*/true);
                matched_tracked = true;
            }
        }
    }

    // Retain latest VA-level residency so textures bound later inherit exact ranks, and untracked VAs still detect
    // stalled mip-residency upgrades before a VkImage is created at `res_gpu_va`.
    PendingVaResidency& vr = va_residency_[target_va];
    const bool was_pending_va = vr.upgrade_req_present != 0;
    vr.completed_rank = completed_rank;
    vr.cap_rank = cap_rank;
    vr.requested_rank = eff_req;
    if (!matched_tracked && is_upgrade_pending_ranks(completed_rank, eff_req, cap_rank)) {
        if (vr.upgrade_req_present == 0) {
            vr.upgrade_req_present = now_p ? now_p : 1u;
            vr.upgrade_req_time = now_t;
            vr.stall_counted = false;
        }
    } else {
        vr.upgrade_req_present = 0;
        vr.upgrade_req_time = {};
        vr.stall_counted = false;
    }
    const bool is_pending_va = vr.upgrade_req_present != 0;
    if (!was_pending_va && is_pending_va)
        pending_upgrades_.fetch_add(1, std::memory_order_relaxed);
    else if (was_pending_va && !is_pending_va)
        pending_upgrades_.fetch_sub(1, std::memory_order_relaxed);
}

void GfxAuditor::on_detile(const TextureInfo& info, DetileSourceKind source_kind, bool has_crc32,
                           uint32_t first_page_crc32, bool source_first_page_zero) {
    if (!audit_textures_enabled())
        return;
    const uint64_t now_p = current_present_.load(std::memory_order_relaxed);
    if (source_first_page_zero && source_kind != DetileSourceKind::Zero && source_kind != DetileSourceKind::Mirror) {
        source_first_page_zero_.fetch_add(1, std::memory_order_relaxed);
        log_unique(mix_hash(0xD3711E00ull, info.gpu_va ? info.gpu_va : info.image_id),
                   "all-zero guest source first page (source=%s) img=#%llu va=0x%llx %ux%u fmt=%u present=%llu",
                   detile_source_kind_name(source_kind), static_cast<unsigned long long>(info.image_id),
                   static_cast<unsigned long long>(info.gpu_va), info.width, info.height, info.dxgi_fmt,
                   static_cast<unsigned long long>(now_p));
    }
    if (!info.image_id)
        return;
    std::lock_guard<std::mutex> lk(mu_);
    TrackedTexture& e = upsert_locked(info);
    ++e.detile_count;
    e.last_detile_present = now_p;
    e.detile_source_kind = source_kind;
    if (has_crc32) {
        e.first_page_crc32 = first_page_crc32;
        e.has_first_page_crc32 = true;
    }
}

void GfxAuditor::on_null_tsharp_bind(uint64_t site_va, uint32_t slot, bool storage, const char* reason) {
    if (!audit_textures_enabled())
        return;
    null_tsharp_binds_.fetch_add(1, std::memory_order_relaxed);
    log_unique(mix_hash(0x7054A8B0ull, site_va ^ (uint64_t(slot) << 32)),
               "null-T# descriptor bind site=0x%llx slot=%u storage=%u reason=%s",
               static_cast<unsigned long long>(site_va), slot, unsigned(storage), reason ? reason : "-");
}

void GfxAuditor::on_sampler0_bind(uint64_t site_va, uint32_t word0, uint32_t word3, const char* reason) {
    if (!audit_textures_enabled())
        return;
    sampler0_binds_.fetch_add(1, std::memory_order_relaxed);
    log_unique(mix_hash(0x5A391E00ull, site_va ^ (uint64_t(word0) << 32) ^ word3),
               "sampler-0 (S# word3==0) descriptor bind site=0x%llx w0=0x%08x w3=0x%08x reason=%s",
               static_cast<unsigned long long>(site_va), word0, word3, reason ? reason : "-");
}

bool GfxAuditor::should_dump_frame_at(uint64_t present_frame, uint64_t busy_base) const noexcept {
    if (!dump_frames_at_enabled())
        return false;
    std::lock_guard<std::mutex> lk(mu_);
    if (dump_frames_at_spec_.empty())
        return false;
    const uint64_t bb = busy_base == UINT64_MAX ? diag::FrameSpec::kNoBusy : busy_base;
    if (dump_frames_at_spec_.has_frame(present_frame, bb))
        return true;
    if (!dump_frames_at_spec_.seconds.empty()) {
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time_).count();
        if (dump_frames_at_spec_.has_second(dt))
            return true;
    }
    return false;
}

bool GfxAuditor::should_check_frame_health(uint64_t present_frame, bool dumping_this_frame) const noexcept {
    if (!frame_health_enabled())
        return false;
    if (dumping_this_frame)
        return true;
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t every = std::max<uint64_t>(1u, cfg_.check_frame_health_every);
    return (present_frame % every) == 0u;
}

FrameHealthReport GfxAuditor::check_frame_health(uint64_t present_frame, VkFormat fmt, uint32_t width, uint32_t height,
                                                 const void* pixels, size_t bytes) {
    if (!frame_health_enabled())
        return {};
    uint64_t magenta_min = 1u;
    {
        std::lock_guard<std::mutex> lk(mu_);
        magenta_min = std::max<uint64_t>(1u, cfg_.magenta_pixel_threshold);
    }
    const FrameHealthReport rep = analyze_frame_health(fmt, width, height, pixels, bytes, magenta_min);
    if (rep.pixels_checked == 0)
        return rep;

    frame_health_checked_.fetch_add(1, std::memory_order_relaxed);
    if (rep.nan_inf_pixels > 0) {
        frame_health_nan_inf_frames_.fetch_add(1, std::memory_order_relaxed);
        frame_health_nan_inf_pixels_.fetch_add(rep.nan_inf_pixels, std::memory_order_relaxed);
    }
    if (rep.magenta_sampler0_pixels >= magenta_min) {
        frame_health_magenta_frames_.fetch_add(1, std::memory_order_relaxed);
        frame_health_magenta_pixels_.fetch_add(rep.magenta_sampler0_pixels, std::memory_order_relaxed);
    }
    if (rep.is_uniform)
        frame_health_uniform_frames_.fetch_add(1, std::memory_order_relaxed);

    if (rep.anomaly) {
        DIAG(gfx_audit_anomaly,
             "kind=frame_health present=%llu dims=%ux%u vk_fmt=%d nan_inf_pixels=%llu "
             "magenta_sampler0_pixels=%llu uniform=%u all_black=%u rgb=%.3f,%.3f,%.3f",
             static_cast<unsigned long long>(present_frame), width, height, int(fmt),
             static_cast<unsigned long long>(rep.nan_inf_pixels),
             static_cast<unsigned long long>(rep.magenta_sampler0_pixels), unsigned(rep.is_uniform),
             unsigned(rep.is_all_black), rep.uniform_rgb[0], rep.uniform_rgb[1], rep.uniform_rgb[2]);
    }
    return rep;
}

std::string GfxAuditor::on_present(uint64_t present_frame, uint64_t busy_base, const GuestPageReader& reader,
                                   const std::string& fallback_dump_dir) {
    if (!any_opt_in_enabled())
        return {};
    current_present_.store(present_frame, std::memory_order_release);
    presents_observed_.fetch_add(1, std::memory_order_relaxed);

    const bool check_stalls = mip_stall_audit_enabled() && pending_upgrades_.load(std::memory_order_relaxed) != 0;
    const bool maybe_dump = dump_textures_enabled();
    if (!check_stalls && !maybe_dump)
        return {};

    struct StalledLog {
        uint64_t image_id = 0;
        uint64_t gpu_va = 0;
        uint8_t resident = 0;
        uint8_t requested = 0;
        uint8_t cap = 0;
        uint64_t age = 0;
    };
    std::vector<StalledLog> newly_stalled;
    std::vector<TrackedTexture> dump_snapshot;
    std::string dump_dir;
    bool do_dump = false;
    bool warn_missing_dir = false;

    {
        std::lock_guard<std::mutex> lk(mu_);
        if (check_stalls) {
            const uint64_t thresh = cfg_.mip_stall_presents ? cfg_.mip_stall_presents : 120u;
            const auto now_t = now_locked();
            const auto min_dur = std::chrono::milliseconds(cfg_.mip_stall_min_ms);
            auto past_wall_floor = [&](std::chrono::steady_clock::time_point req_t) -> bool {
                return cfg_.mip_stall_min_ms == 0 || (now_t >= req_t && (now_t - req_t) >= min_dur);
            };
            for (auto& [id, e] : textures_) {
                if (e.upgrade_req_present == 0 || e.stall_counted)
                    continue;
                if (present_frame > e.upgrade_req_present && (present_frame - e.upgrade_req_present) > thresh &&
                    past_wall_floor(e.upgrade_req_time)) {
                    e.stall_counted = true;
                    stalled_mip_upgrades_.fetch_add(1, std::memory_order_relaxed);
                    newly_stalled.push_back({id, e.gpu_va, e.resident_rank, e.requested_rank, e.cap_rank,
                                             present_frame - e.upgrade_req_present});
                }
            }
            for (auto& [va, vr] : va_residency_) {
                if (vr.upgrade_req_present == 0 || vr.stall_counted)
                    continue;
                if (present_frame > vr.upgrade_req_present && (present_frame - vr.upgrade_req_present) > thresh &&
                    past_wall_floor(vr.upgrade_req_time)) {
                    vr.stall_counted = true;
                    stalled_mip_upgrades_.fetch_add(1, std::memory_order_relaxed);
                    newly_stalled.push_back({0, va, vr.completed_rank, vr.requested_rank, vr.cap_rank,
                                             present_frame - vr.upgrade_req_present});
                }
            }
        }

        if (maybe_dump && !dump_textures_spec_.empty() && !dumped_presents_.contains(present_frame)) {
            const uint64_t bb = busy_base == UINT64_MAX ? diag::FrameSpec::kNoBusy : busy_base;
            bool matched = dump_textures_spec_.has_frame(present_frame, bb);
            if (!matched && !dump_textures_spec_.seconds.empty()) {
                const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time_).count();
                matched = dump_textures_spec_.has_second(dt);
            }
            if (matched) {
                dump_dir = !cfg_.dump_textures_dir.empty() ? cfg_.dump_textures_dir : fallback_dump_dir;
                if (dump_dir.empty()) {
                    if (!missing_tex_dir_warned_) {
                        missing_tex_dir_warned_ = true;
                        warn_missing_dir = true;
                    }
                    dump_textures_spec_ = {};
                    update_flags_locked();
                } else {
                    dumped_presents_.insert(present_frame);
                    do_dump = true;
                    dump_snapshot.reserve(textures_.size());
                    for (const auto& [id, e] : textures_) {
                        if (e.gpu_va != 0 || e.streamed || !e.bindless_slots.empty() || e.detile_count > 0)
                            dump_snapshot.push_back(e);
                    }
                }
            }
        }
    }

    if (warn_missing_dir) {
        DIAG(gfx_audit_config, "var=GFX_DUMP_TEXTURES_FRAME why=missing_dump_dir");
    }

    // Emit stall events off-lock (once per stalled texture; rate-limited by DIAG).
    for (const StalledLog& s : newly_stalled) {
        DIAG(gpu_texture_mip_stall,
             "va=0x%llx img=%llu resident_rank=%u requested_rank=%u cap_rank=%u unresolved_presents=%llu",
             static_cast<unsigned long long>(s.gpu_va), static_cast<unsigned long long>(s.image_id),
             unsigned(s.resident), unsigned(s.requested), unsigned(s.cap), static_cast<unsigned long long>(s.age));
    }

    if (!do_dump)
        return {};

    // Off-lock: compute first_page_crc32 for any texture that hasn't been hashed yet.
    if (reader) {
        std::vector<uint8_t> page_buf;
        for (TrackedTexture& e : dump_snapshot) {
            if (e.has_first_page_crc32 || e.gpu_va == 0)
                continue;
            const uint64_t to_read = e.guest_bytes ? std::min<uint64_t>(e.guest_bytes, 65536ull) : 4096ull;
            page_buf.clear();
            if (reader(e.gpu_va, to_read, page_buf) && !page_buf.empty()) {
                e.first_page_crc32 = crc32_bytes(page_buf.data(), page_buf.size());
                e.has_first_page_crc32 = true;
            }
        }
    }

    std::sort(dump_snapshot.begin(), dump_snapshot.end(), [](const TrackedTexture& a, const TrackedTexture& b) {
        if (a.gpu_va != b.gpu_va)
            return a.gpu_va < b.gpu_va;
        return a.image_id < b.image_id;
    });

    int dir_err = 0;
    if (!ensure_directory(dump_dir, &dir_err)) {
        DIAG(gfx_audit_config, "var=GFX_DUMP_TEXTURES_DIR path=%s why=mkdir_failed os_error=%d", dump_dir.c_str(),
             dir_err);
        return {};
    }

    char fname[64];
    std::snprintf(fname, sizeof fname, "/textures_f%llu.tsv", static_cast<unsigned long long>(present_frame));
    const std::string out_path = dump_dir + fname;
    const std::string tmp_path = out_path + ".tmp";
    FILE* f = std::fopen(tmp_path.c_str(), "w");
    if (!f) {
        DIAG(gfx_audit_config, "var=GFX_DUMP_TEXTURES_DIR path=%s why=open_failed os_error=%d", tmp_path.c_str(),
             errno);
        return {};
    }

    std::fputs("gpu_va\twidth\theight\tmips\tdxgi_fmt\tresident_rank\tcap_rank\trequested_rank\t"
               "detile_count\tlast_detile_present\tdetile_source_kind\tfirst_page_crc32\t"
               "bindless_slots\tage_since_upgrade_req_frames\n",
               f);

    std::string slots_str;
    for (const TrackedTexture& e : dump_snapshot) {
        slots_str.clear();
        if (e.bindless_slots.empty()) {
            slots_str = "-";
        } else {
            for (size_t i = 0; i < e.bindless_slots.size(); ++i) {
                if (i)
                    slots_str.push_back(',');
                slots_str += std::to_string(e.bindless_slots[i]);
            }
        }
        const uint64_t age = (e.upgrade_req_present != 0 && present_frame >= e.upgrade_req_present &&
                              is_upgrade_pending_ranks(e.resident_rank, e.requested_rank, e.cap_rank))
                                 ? (present_frame - e.upgrade_req_present)
                                 : 0ull;
        std::fprintf(
            f, "0x%llx\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%llu\t%llu\t%s\t0x%08x\t%s\t%llu\n",
            static_cast<unsigned long long>(e.gpu_va), e.width, e.height, e.mips, e.dxgi_fmt, unsigned(e.resident_rank),
            unsigned(e.cap_rank), unsigned(e.requested_rank), static_cast<unsigned long long>(e.detile_count),
            static_cast<unsigned long long>(e.last_detile_present), detile_source_kind_name(e.detile_source_kind),
            e.first_page_crc32, slots_str.c_str(), static_cast<unsigned long long>(age));
    }
    const bool closed_ok = std::fclose(f) == 0;
    if (!closed_ok || std::rename(tmp_path.c_str(), out_path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        DIAG(gfx_audit_config, "var=GFX_DUMP_TEXTURES_DIR path=%s why=write_failed", out_path.c_str());
        return {};
    }

    texture_dumps_.fetch_add(1, std::memory_order_relaxed);
    DIAG(gfx_audit_dump, "textures=%zu present=%llu path=%s", dump_snapshot.size(),
         static_cast<unsigned long long>(present_frame), out_path.c_str());
    return out_path;
}

GfxAuditor::Snapshot GfxAuditor::counts() const noexcept {
    Snapshot c{};
    c.stalled_mip_upgrades = stalled_mip_upgrades_.load(std::memory_order_relaxed);
    c.active_pending_mip_upgrades = pending_upgrades_.load(std::memory_order_relaxed);
    c.null_tsharp_binds = null_tsharp_binds_.load(std::memory_order_relaxed);
    c.sampler0_binds = sampler0_binds_.load(std::memory_order_relaxed);
    c.source_first_page_zero = source_first_page_zero_.load(std::memory_order_relaxed);
    c.frame_health_checked = frame_health_checked_.load(std::memory_order_relaxed);
    c.frame_health_nan_inf_frames = frame_health_nan_inf_frames_.load(std::memory_order_relaxed);
    c.frame_health_nan_inf_pixels = frame_health_nan_inf_pixels_.load(std::memory_order_relaxed);
    c.frame_health_magenta_frames = frame_health_magenta_frames_.load(std::memory_order_relaxed);
    c.frame_health_magenta_pixels = frame_health_magenta_pixels_.load(std::memory_order_relaxed);
    c.frame_health_uniform_frames = frame_health_uniform_frames_.load(std::memory_order_relaxed);
    c.texture_dumps = texture_dumps_.load(std::memory_order_relaxed);
    c.presents_observed = presents_observed_.load(std::memory_order_relaxed);
    return c;
}

std::string GfxAuditor::format_gfx_audit_summary() const {
    if (!any_opt_in_enabled())
        return {};
    const Snapshot c = counts();
    char buf[384];
    std::snprintf(buf, sizeof buf,
                  "gfx_audit: stalled_mip_upgrades=%llu pending_mip_upgrades=%llu null_tsharp_binds=%llu "
                  "sampler0_binds=%llu source_first_page_zero=%llu "
                  "frame_health(checked=%llu nan_inf_frames=%llu nan_inf_px=%llu magenta_frames=%llu "
                  "magenta_px=%llu uniform_frames=%llu) texture_dumps=%llu",
                  static_cast<unsigned long long>(c.stalled_mip_upgrades),
                  static_cast<unsigned long long>(c.active_pending_mip_upgrades),
                  static_cast<unsigned long long>(c.null_tsharp_binds),
                  static_cast<unsigned long long>(c.sampler0_binds),
                  static_cast<unsigned long long>(c.source_first_page_zero),
                  static_cast<unsigned long long>(c.frame_health_checked),
                  static_cast<unsigned long long>(c.frame_health_nan_inf_frames),
                  static_cast<unsigned long long>(c.frame_health_nan_inf_pixels),
                  static_cast<unsigned long long>(c.frame_health_magenta_frames),
                  static_cast<unsigned long long>(c.frame_health_magenta_pixels),
                  static_cast<unsigned long long>(c.frame_health_uniform_frames),
                  static_cast<unsigned long long>(c.texture_dumps));
    return buf;
}

void GfxAuditor::report_summary_once() noexcept {
    if (!any_opt_in_enabled())
        return;
    if (summary_reported_.exchange(true, std::memory_order_acq_rel))
        return;
    const std::string line = format_gfx_audit_summary();
    if (line.empty())
        return;
    std::fprintf(stdout, "[gfx] %s\n", line.c_str());
    std::fflush(stdout);
}

} // namespace host::gfx
