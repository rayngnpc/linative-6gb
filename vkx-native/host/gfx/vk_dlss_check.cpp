#include "diag/diag.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <optional>
#include <string>

#include "gfx/vk_backend.h"
#include "gfx/vk_dlss_state.h"

namespace host::gfx {

void normalize_fg_near_far(float raw_near, float raw_far, bool depth_inverted, float& out_near,
                           float& out_far) noexcept {
    float near_p = raw_near;
    float far_p = raw_far;
    if (depth_inverted) {
        const bool far_is_valid_near = std::isfinite(far_p) && far_p > 1e-4f;
        const bool swapped_finite = std::isfinite(near_p) && far_is_valid_near && near_p > far_p;
        const bool swapped_infinite = !std::isfinite(near_p) && far_is_valid_near;
        if (swapped_finite || swapped_infinite)
            std::swap(near_p, far_p);
    }
    if (!std::isfinite(near_p) || near_p <= 1e-4f)
        near_p = 0.1f;
    if (!std::isfinite(far_p) || far_p <= near_p + 0.1f)
        far_p = std::max(near_p * 1000.0f, 10000.0f);
    out_near = near_p;
    out_far = far_p;
}

DlssParamValidation validate_dlss_rr_capture_params(const DlssRrCaptureCheckInput& in) noexcept {
    DlssParamValidation v{};
    if (in.gbuf0_w == 0 || in.gbuf0_h == 0) {
        v.dim_detail = "gbuf0_zero_extent";
    } else if (in.gbuf1_w != in.gbuf0_w || in.gbuf1_h != in.gbuf0_h) {
        v.dim_detail = "gbuf1_dim_mismatch";
    } else if (in.gbuf2_w != in.gbuf0_w || in.gbuf2_h != in.gbuf0_h) {
        v.dim_detail = "gbuf2_dim_mismatch";
    } else if (in.depth_w != in.gbuf0_w || in.depth_h != in.gbuf0_h) {
        v.dim_detail = "depth_dim_mismatch";
    }

    if (in.has_camera) {
        bool basis_finite = true;
        for (int i = 0; i < 3; ++i) {
            if (!std::isfinite(in.cam_right[i]) || !std::isfinite(in.cam_up[i]) || !std::isfinite(in.cam_fwd[i])) {
                basis_finite = false;
                break;
            }
        }
        if (!basis_finite) {
            v.nonfinite_detail = "camera_basis_nonfinite";
        } else {
            auto dot3 = [](const float a[3], const float b[3]) noexcept {
                return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            };
            const float r_len = std::sqrt(dot3(in.cam_right, in.cam_right));
            const float u_len = std::sqrt(dot3(in.cam_up, in.cam_up));
            const float f_len = std::sqrt(dot3(in.cam_fwd, in.cam_fwd));
            if (r_len < 1e-4f || u_len < 1e-4f || f_len < 1e-4f) {
                v.camera_detail = "camera_basis_zero_len";
            } else if (std::fabs(r_len - 1.0f) > 0.1f || std::fabs(u_len - 1.0f) > 0.1f ||
                       std::fabs(f_len - 1.0f) > 0.1f) {
                v.camera_detail = "camera_basis_non_unit";
            } else {
                const float cos_ru = dot3(in.cam_right, in.cam_up) / (r_len * u_len);
                const float cos_rf = dot3(in.cam_right, in.cam_fwd) / (r_len * f_len);
                const float cos_uf = dot3(in.cam_up, in.cam_fwd) / (u_len * f_len);
                if (std::fabs(cos_ru) > 0.1f || std::fabs(cos_rf) > 0.1f || std::fabs(cos_uf) > 0.1f)
                    v.camera_detail = "camera_basis_non_orthogonal";
            }
        }

        if (!std::isfinite(in.tan_half_fov_x) || !std::isfinite(in.tan_half_fov_y)) {
            if (!v.nonfinite_detail)
                v.nonfinite_detail = "tan_half_fov_nonfinite";
        } else if (in.tan_half_fov_x <= 0.0f || in.tan_half_fov_y <= 0.0f) {
            if (!v.camera_detail)
                v.camera_detail = "tan_half_fov_nonpositive";
        }
    }
    return v;
}

DlssParamValidation validate_dlss_eval_params(const DlssEvalCheckInput& in) noexcept {
    DlssParamValidation v{};
    if (in.render_w == 0 || in.render_h == 0 || in.output_w == 0 || in.output_h == 0) {
        v.dim_detail = "eval_zero_extent";
    } else if (in.color_w > 0 && in.color_h > 0 && (in.color_w < in.render_w || in.color_h < in.render_h)) {
        v.dim_detail = "color_smaller_than_render";
    } else if (in.depth_w > 0 && in.depth_h > 0 && (in.depth_w < in.render_w || in.depth_h < in.render_h)) {
        v.dim_detail = "depth_smaller_than_render";
    } else if (in.mv_w > 0 && in.mv_h > 0 && (in.mv_w < in.render_w || in.mv_h < in.render_h)) {
        v.dim_detail = "mv_smaller_than_render";
    } else if (in.output_res_w > 0 && in.output_res_h > 0 &&
               (in.output_res_w < in.output_w || in.output_res_h < in.output_h)) {
        v.dim_detail = "output_smaller_than_target";
    } else if ((in.rr_gbuf_w > 0 || in.rr_gbuf_h > 0) && (in.rr_gbuf_w < in.render_w || in.rr_gbuf_h < in.render_h)) {
        v.dim_detail = "rr_gbuf_smaller_than_render";
    } else if (in.rr_pre_transp_w > 0 && in.rr_pre_transp_h > 0 &&
               (in.rr_pre_transp_w < in.render_w || in.rr_pre_transp_h < in.render_h)) {
        v.dim_detail = "rr_pre_transp_smaller_than_render";
    } else if (in.rr_pre_transp_w > 0 && in.rr_pre_transp_h > 0 && in.color_w > 0 && in.color_h > 0 &&
               (in.rr_pre_transp_w != in.color_w || in.rr_pre_transp_h != in.color_h)) {
        v.dim_detail = "rr_pre_transp_vs_color_dim_mismatch";
    } else if (in.fg_hudless_w > 0 && in.fg_hudless_h > 0 &&
               (in.fg_hudless_w != in.output_w || in.fg_hudless_h != in.output_h)) {
        v.dim_detail = "fg_hudless_dim_mismatch";
    }

    auto set_nonfinite = [&](const char* detail) noexcept {
        if (!v.nonfinite_detail)
            v.nonfinite_detail = detail;
    };
    if (!std::isfinite(in.jitter_x) || !std::isfinite(in.jitter_y))
        set_nonfinite("jitter_nonfinite");
    if (!std::isfinite(in.mv_scale_x) || !std::isfinite(in.mv_scale_y))
        set_nonfinite("mv_scale_nonfinite");
    if (in.check_exposure) {
        if (!std::isfinite(in.pre_exposure) || !std::isfinite(in.exposure_scale))
            set_nonfinite("exposure_nonfinite");
        if (!std::isfinite(in.frame_time_delta_ms))
            set_nonfinite("frame_time_delta_nonfinite");
    }
    if (in.check_camera_fov) {
        if (!std::isfinite(in.camera_fov)) {
            set_nonfinite("camera_fov_nonfinite");
        } else if (in.camera_fov < 0.0f || (!in.allow_zero_fov && in.camera_fov <= 0.0f)) {
            v.camera_detail = "camera_fov_nonpositive";
        }
    }
    if (in.check_camera_planes) {
        if (std::isnan(in.camera_near) || std::isnan(in.camera_far)) {
            set_nonfinite("camera_planes_nan");
        } else if ((std::isinf(in.camera_near) && in.camera_near < 0.0f) ||
                   (std::isinf(in.camera_far) && in.camera_far < 0.0f)) {
            set_nonfinite("camera_planes_neginf");
        } else if (std::isinf(in.camera_near) && std::isinf(in.camera_far)) {
            set_nonfinite("camera_planes_both_inf");
        } else if (std::isinf(in.camera_near) || std::isinf(in.camera_far)) {
            // Infinite reverse-Z intentionally passes camera_far == +Inf (or FFX-swapped camera_near == +Inf with a
            // valid finite camera_far > 0) before normalize_fg_near_far().
            if (!in.inverted_depth) {
                set_nonfinite("camera_planes_inf_non_inverted");
            } else if (std::isinf(in.camera_near) && !(std::isfinite(in.camera_far) && in.camera_far > 0.0f)) {
                set_nonfinite("camera_near_inf_invalid_far");
            }
        }
    }
    return v;
}

DlssParamValidation validate_dlss_hudless_hdr_params(const DlssHudlessHdrParams& hdr) noexcept {
    DlssParamValidation v{};
    if (!hdr.enabled)
        return v;
    if (!std::isfinite(hdr.peak_nits)) {
        v.nonfinite_detail = "hdr_peak_nits_nonfinite";
    } else if (!std::isfinite(hdr.knee_ratio)) {
        v.nonfinite_detail = "hdr_knee_ratio_nonfinite";
    } else if (!std::isfinite(hdr.rolloff)) {
        v.nonfinite_detail = "hdr_rolloff_nonfinite";
    } else if (!std::isfinite(hdr.black_pt)) {
        v.nonfinite_detail = "hdr_black_pt_nonfinite";
    } else if (!std::isfinite(hdr.paper_white_scale)) {
        v.nonfinite_detail = "hdr_paper_white_nonfinite";
    } else if (!std::isfinite(hdr.contrast)) {
        v.nonfinite_detail = "hdr_contrast_nonfinite";
    } else {
        for (int k = 0; k < 9; ++k) {
            if (!std::isfinite(hdr.xyz_to_rec2020[k])) {
                v.nonfinite_detail = "hdr_matrix_nonfinite";
                break;
            }
        }
    }
    if (!v.has_nonfinite()) {
        if (hdr.peak_nits < 80.0f || hdr.peak_nits > 10000.0f) {
            v.range_detail = "hdr_peak_nits_out_of_range";
        } else if (hdr.knee_ratio <= 0.0f || hdr.knee_ratio >= 1.0f) {
            v.range_detail = "hdr_knee_ratio_out_of_range";
        } else if (hdr.rolloff < 0.0f) {
            v.range_detail = "hdr_rolloff_out_of_range";
        } else if (hdr.paper_white_scale <= 0.0f) {
            v.range_detail = "hdr_paper_white_out_of_range";
        } else if (hdr.contrast <= 0.0f) {
            v.range_detail = "hdr_contrast_out_of_range";
        } else {
            float msum = 0.0f;
            for (int k = 0; k < 9; ++k)
                msum += std::fabs(hdr.xyz_to_rec2020[k]);
            if (msum <= 0.1f)
                v.range_detail = "hdr_matrix_degenerate";
        }
    }
    return v;
}

std::string format_dlss_stop_summary(const DlssStopSummary& s) {
    const bool any_enabled = (s.sr_mode != DlssSrMode::Off) || s.sr_active || s.rr_enabled || s.rr_active ||
                             s.nr_enabled || s.nr_active || (s.fg_mode != DlssFgMode::Off) || s.fg_active;
    const bool any_counts = s.sr_creates || s.sr_evals || s.rr_creates || s.rr_gbuf_captures ||
                            s.rr_pre_transp_captures || s.rr_pre_transp_bound || s.rr_evals || s.nr_creates ||
                            s.nr_evals || s.fg_creates || s.fg_hudless_captures || s.fg_evals ||
                            s.fg_generated_presented || s.fg_skipped;
    if (!any_enabled && !any_counts)
        return {};
    char buf[640];
    if (s.nr_enabled || s.nr_active || s.nr_creates || s.nr_evals) {
        std::snprintf(
            buf, sizeof buf,
            "dlss: sr(mode=%s active=%d creates=%llu evals=%llu) "
            "rr(on=%d active=%d creates=%llu gbuf_cap=%llu pre_transp_cap=%llu pre_transp_bound=%llu "
            "evals=%llu) "
            "nr(on=%d active=%d creates=%llu evals=%llu) "
            "fg(mode=%s active=%d N=%u creates=%llu hudless_cap=%llu evals=%llu gen_presented=%llu "
            "skipped=%llu)",
            dlss_sr_mode_name(s.sr_mode), int(s.sr_active), static_cast<unsigned long long>(s.sr_creates),
            static_cast<unsigned long long>(s.sr_evals), int(s.rr_enabled), int(s.rr_active),
            static_cast<unsigned long long>(s.rr_creates), static_cast<unsigned long long>(s.rr_gbuf_captures),
            static_cast<unsigned long long>(s.rr_pre_transp_captures),
            static_cast<unsigned long long>(s.rr_pre_transp_bound), static_cast<unsigned long long>(s.rr_evals),
            int(s.nr_enabled), int(s.nr_active), static_cast<unsigned long long>(s.nr_creates),
            static_cast<unsigned long long>(s.nr_evals), dlss_fg_mode_name(s.fg_mode), int(s.fg_active),
            s.fg_multi_frame_count, static_cast<unsigned long long>(s.fg_creates),
            static_cast<unsigned long long>(s.fg_hudless_captures), static_cast<unsigned long long>(s.fg_evals),
            static_cast<unsigned long long>(s.fg_generated_presented), static_cast<unsigned long long>(s.fg_skipped));
    } else {
        std::snprintf(
            buf, sizeof buf,
            "dlss: sr(mode=%s active=%d creates=%llu evals=%llu) "
            "rr(on=%d active=%d creates=%llu gbuf_cap=%llu pre_transp_cap=%llu pre_transp_bound=%llu "
            "evals=%llu) "
            "fg(mode=%s active=%d N=%u creates=%llu hudless_cap=%llu evals=%llu gen_presented=%llu "
            "skipped=%llu)",
            dlss_sr_mode_name(s.sr_mode), int(s.sr_active), static_cast<unsigned long long>(s.sr_creates),
            static_cast<unsigned long long>(s.sr_evals), int(s.rr_enabled), int(s.rr_active),
            static_cast<unsigned long long>(s.rr_creates), static_cast<unsigned long long>(s.rr_gbuf_captures),
            static_cast<unsigned long long>(s.rr_pre_transp_captures),
            static_cast<unsigned long long>(s.rr_pre_transp_bound), static_cast<unsigned long long>(s.rr_evals),
            dlss_fg_mode_name(s.fg_mode), int(s.fg_active), s.fg_multi_frame_count,
            static_cast<unsigned long long>(s.fg_creates), static_cast<unsigned long long>(s.fg_hudless_captures),
            static_cast<unsigned long long>(s.fg_evals), static_cast<unsigned long long>(s.fg_generated_presented),
            static_cast<unsigned long long>(s.fg_skipped));
    }
    return std::string(buf);
}

std::string VkDeviceContext::format_dlss_stop_summary(const SubmitStats& gs) const {
    DlssStopSummary s{};
    s.sr_mode = config_.dlss_sr_mode;
    s.sr_active = dlss_sr_active_;
    s.sr_creates = dlss_sr_create_count();
    s.sr_evals = dlss_sr_eval_count();
    s.rr_enabled = config_.dlss_rr;
    s.rr_active = dlss_rr_active();
    s.rr_creates = dlss_rr_create_count();
    s.rr_gbuf_captures = dlss_rr_capture_count();
    s.rr_pre_transp_captures = dlss_rr_pre_transp_capture_count();
    s.rr_pre_transp_bound = dlss_rr_pre_transp_bound_count();
    s.rr_evals = dlss_rr_eval_count();
    s.nr_enabled = config_.dlss_nr;
    s.nr_active = dlss_nr_active_;
    s.nr_creates = dlss_nr_create_count();
    s.nr_evals = dlss_nr_eval_count();
    s.fg_mode = config_.dlss_fg_mode;
    s.fg_active = dlss_fg_active_;
    s.fg_multi_frame_count = dlss_fg_multi_frame_count_;
    s.fg_creates = dlss_fg_create_count();
    s.fg_hudless_captures = dlss_fg_hudless_capture_count();
    s.fg_evals = gs.fg_real_frames;
    s.fg_generated_presented = gs.fg_generated_frames;
    s.fg_skipped = gs.fg_skipped_frames;
    return host::gfx::format_dlss_stop_summary(s);
}

namespace {

// Per-hook diag::Sites with count_by=hook so one noisy hook never rate-limits a first occurrence from another hook.
diag::Site& dlss_hook_stale_site(const char* hook) noexcept {
    static diag::Site s_rr_gbuf{diag::Ev::gpu_dlss_hook_stale, __FILE__, __LINE__, "count_by=hook hook=rr_gbuffer"};
    static diag::Site s_rr_pt{diag::Ev::gpu_dlss_hook_stale, __FILE__, __LINE__, "count_by=hook hook=rr_pre_transp"};
    static diag::Site s_fg_hl{diag::Ev::gpu_dlss_hook_stale, __FILE__, __LINE__, "count_by=hook hook=fg_hudless"};
    if (std::strcmp(hook, "rr_gbuffer") == 0)
        return s_rr_gbuf;
    if (std::strcmp(hook, "rr_pre_transp") == 0)
        return s_rr_pt;
    if (std::strcmp(hook, "fg_hudless") == 0)
        return s_fg_hl;
    static std::mutex mu;
    static auto& extra = *new std::map<std::string, std::optional<diag::Site>>;
    std::lock_guard lock(mu);
    const std::string group = std::string("count_by=hook hook=") + hook;
    auto [it, first] = extra.try_emplace(group);
    if (first)
        it->second.emplace(diag::Ev::gpu_dlss_hook_stale, __FILE__, __LINE__, it->first.c_str());
    return *it->second;
}

diag::Site& dlss_hook_anomaly_site(const char* hook) noexcept {
    static diag::Site s_rr_cap{diag::Ev::gpu_dlss_hook_anomaly, __FILE__, __LINE__, "count_by=hook hook=rr_capture"};
    static diag::Site s_sr_ev{diag::Ev::gpu_dlss_hook_anomaly, __FILE__, __LINE__, "count_by=hook hook=sr_eval"};
    static diag::Site s_rr_ev{diag::Ev::gpu_dlss_hook_anomaly, __FILE__, __LINE__, "count_by=hook hook=rr_eval"};
    static diag::Site s_fg_hl{diag::Ev::gpu_dlss_hook_anomaly, __FILE__, __LINE__, "count_by=hook hook=fg_hudless"};
    static diag::Site s_fg_ev{diag::Ev::gpu_dlss_hook_anomaly, __FILE__, __LINE__, "count_by=hook hook=fg_eval"};
    static diag::Site s_nr_ev{diag::Ev::gpu_dlss_hook_anomaly, __FILE__, __LINE__, "count_by=hook hook=nr_eval"};
    if (std::strcmp(hook, "rr_capture") == 0)
        return s_rr_cap;
    if (std::strcmp(hook, "sr_eval") == 0)
        return s_sr_ev;
    if (std::strcmp(hook, "rr_eval") == 0)
        return s_rr_ev;
    if (std::strcmp(hook, "fg_hudless") == 0)
        return s_fg_hl;
    if (std::strcmp(hook, "fg_eval") == 0)
        return s_fg_ev;
    if (std::strcmp(hook, "nr_eval") == 0)
        return s_nr_ev;
    static std::mutex mu;
    static auto& extra = *new std::map<std::string, std::optional<diag::Site>>;
    std::lock_guard lock(mu);
    const std::string group = std::string("count_by=hook hook=") + hook;
    auto [it, first] = extra.try_emplace(group);
    if (first)
        it->second.emplace(diag::Ev::gpu_dlss_hook_anomaly, __FILE__, __LINE__, it->first.c_str());
    return *it->second;
}

} // namespace

DlssHookCheckStats DlssHookChecker::stats() const noexcept {
    DlssHookCheckStats s{};
    s.checks_run = checks_run_.load(std::memory_order_relaxed);
    s.stale_rr = stale_rr_.load(std::memory_order_relaxed);
    s.stale_pre_transp = stale_pre_transp_.load(std::memory_order_relaxed);
    s.stale_hudless = stale_hudless_.load(std::memory_order_relaxed);
    s.anomalies_nonfinite = anomalies_nonfinite_.load(std::memory_order_relaxed);
    s.anomalies_dim_mismatch = anomalies_dim_mismatch_.load(std::memory_order_relaxed);
    s.anomalies_bad_camera = anomalies_bad_camera_.load(std::memory_order_relaxed);
    s.anomalies_out_of_range = anomalies_out_of_range_.load(std::memory_order_relaxed);
    s.hook_drops = hook_drops_.load(std::memory_order_relaxed);
    return s;
}

void DlssHookChecker::reset_stats() noexcept {
    checks_run_.store(0, std::memory_order_relaxed);
    stale_rr_.store(0, std::memory_order_relaxed);
    stale_pre_transp_.store(0, std::memory_order_relaxed);
    stale_hudless_.store(0, std::memory_order_relaxed);
    anomalies_nonfinite_.store(0, std::memory_order_relaxed);
    anomalies_dim_mismatch_.store(0, std::memory_order_relaxed);
    anomalies_bad_camera_.store(0, std::memory_order_relaxed);
    anomalies_out_of_range_.store(0, std::memory_order_relaxed);
    hook_drops_.store(0, std::memory_order_relaxed);
    rr_evals_without_capture_.store(0, std::memory_order_relaxed);
    rr_pre_transp_evals_without_capture_.store(0, std::memory_order_relaxed);
    fg_hudless_evals_without_capture_.store(0, std::memory_order_relaxed);
    rr_never_captured_emitted_.store(false, std::memory_order_relaxed);
    rr_pre_transp_never_captured_emitted_.store(false, std::memory_order_relaxed);
    fg_hudless_never_captured_emitted_.store(false, std::memory_order_relaxed);
}

void DlssHookChecker::record_validation_slow(const char* hook, uint64_t frame, const DlssParamValidation& v) noexcept {
    checks_run_.fetch_add(1, std::memory_order_relaxed);
    auto emit_anomaly = [&](const char* kind, const char* detail) noexcept {
        diag::Site& site = dlss_hook_anomaly_site(hook);
        uint64_t n = 0;
        if (diag::hit(site, n))
            diag::emit(site, n, "kind=%s frame=%llu detail=%s", kind, static_cast<unsigned long long>(frame), detail);
    };
    if (v.has_nonfinite()) {
        anomalies_nonfinite_.fetch_add(1, std::memory_order_relaxed);
        emit_anomaly("nonfinite", v.nonfinite_detail);
    }
    if (v.has_dim_mismatch()) {
        anomalies_dim_mismatch_.fetch_add(1, std::memory_order_relaxed);
        emit_anomaly("dim_mismatch", v.dim_detail);
    }
    if (v.has_bad_camera()) {
        anomalies_bad_camera_.fetch_add(1, std::memory_order_relaxed);
        emit_anomaly("bad_camera", v.camera_detail);
    }
    if (v.has_out_of_range()) {
        anomalies_out_of_range_.fetch_add(1, std::memory_order_relaxed);
        emit_anomaly("out_of_range", v.range_detail);
    }
}

void DlssHookChecker::check_rr_capture_slow(uint64_t frame, const DlssRrCaptureCheckInput& in) noexcept {
    record_validation_slow("rr_capture", frame, validate_dlss_rr_capture_params(in));
}

void DlssHookChecker::check_hudless_hdr_slow(uint64_t frame, const DlssHudlessHdrParams& hdr) noexcept {
    record_validation_slow("fg_hudless", frame, validate_dlss_hudless_hdr_params(hdr));
}

void DlssHookChecker::check_eval_slow(const char* hook, uint64_t frame, const DlssEvalCheckInput& in) noexcept {
    record_validation_slow(hook, frame, validate_dlss_eval_params(in));
}

void DlssHookChecker::check_freshness_slow(DlssHookKind kind, bool valid, bool seen_any, uint64_t capture_frame,
                                           uint64_t eval_frame) noexcept {
    checks_run_.fetch_add(1, std::memory_order_relaxed);
    const char* hook = "rr_gbuffer";
    std::atomic<uint64_t>* stale_counter = &stale_rr_;
    std::atomic<uint64_t>* evals_without_capture = &rr_evals_without_capture_;
    std::atomic<bool>* never_captured_emitted = &rr_never_captured_emitted_;
    switch (kind) {
    case DlssHookKind::RrGbuffer:
        break;
    case DlssHookKind::RrPreTransp:
        hook = "rr_pre_transp";
        stale_counter = &stale_pre_transp_;
        evals_without_capture = &rr_pre_transp_evals_without_capture_;
        never_captured_emitted = &rr_pre_transp_never_captured_emitted_;
        break;
    case DlssHookKind::FgHudless:
        hook = "fg_hudless";
        stale_counter = &stale_hudless_;
        evals_without_capture = &fg_hudless_evals_without_capture_;
        never_captured_emitted = &fg_hudless_never_captured_emitted_;
        break;
    }

    if (!seen_any) {
        const uint64_t misses = evals_without_capture->fetch_add(1, std::memory_order_relaxed) + 1;
        if (misses >= kNeverCapturedGraceEvals && !never_captured_emitted->exchange(true, std::memory_order_relaxed)) {
            stale_counter->fetch_add(1, std::memory_order_relaxed);
            diag::Site& site = dlss_hook_stale_site(hook);
            uint64_t n = 0;
            if (diag::hit(site, n)) {
                diag::emit(site, n, "reason=never_captured frame=%llu evals=%llu",
                           static_cast<unsigned long long>(eval_frame), static_cast<unsigned long long>(misses));
            }
        }
        return;
    }
    evals_without_capture->store(0, std::memory_order_relaxed);

    const char* reason = nullptr;
    if (!valid) {
        reason = "missing";
    } else if (is_dlss_capture_stale(capture_frame, eval_frame)) {
        reason = "stale_frame";
    } else {
        return;
    }
    stale_counter->fetch_add(1, std::memory_order_relaxed);
    const uint64_t age = (eval_frame >= capture_frame) ? (eval_frame - capture_frame) : 0ull;
    diag::Site& site = dlss_hook_stale_site(hook);
    uint64_t n = 0;
    if (diag::hit(site, n)) {
        diag::emit(site, n, "reason=%s frame=%llu capture_frame=%llu age=%llu", reason,
                   static_cast<unsigned long long>(eval_frame), static_cast<unsigned long long>(capture_frame),
                   static_cast<unsigned long long>(age));
    }
}

void DlssHookChecker::note_drop_slow(const char* hook, const char* reason, uint64_t frame) noexcept {
    hook_drops_.fetch_add(1, std::memory_order_relaxed);
    diag::Site& site = dlss_hook_stale_site(hook);
    uint64_t n = 0;
    if (diag::hit(site, n)) {
        diag::emit(site, n, "reason=%s frame=%llu", reason, static_cast<unsigned long long>(frame));
    }
}

void VkDeviceContext::reset_dlss_hook_check_for_test() noexcept {
    std::lock_guard<std::mutex> evl(dlss_->eval_mutex);
    dlss_hook_checker_.reset_stats();
    dlss_->rr_capture_valid = false;
    dlss_->rr_capture_frame = 0;
    dlss_->rr_capture_seen_any = false;
    dlss_->rr_pre_transp_valid = false;
    dlss_->rr_pre_transp_src_image = VK_NULL_HANDLE;
    dlss_->rr_pre_transp_frame = 0;
    dlss_->rr_pre_transp_seen_any = false;
    {
        std::lock_guard<std::mutex> hl(dlss_->fg_hudless_state_mutex);
        dlss_->fg_hudless_queue.clear();
        dlss_->fg_hudless_seen_any = false;
    }
}

} // namespace host::gfx
