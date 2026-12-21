// The graphics layer's one reader of the environment: the GFX_* variables of standalone tools and tests mapped onto
// VkBackendConfig (vk_config.h). A host that builds its config itself sets read_standalone_env false and none of this
// runs, except the variables such a host delegates to this layer (apply_standalone_diag_env). Only a variable that is
// set (and non-empty) changes its field; a boolean reads 1/true/on/yes or 0/false/off/no, a diagnostic mode those in
// any case plus warn (and stop where it has one), and anything else stops loudly naming the variable.

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>

#include "diag/config_parse.h"
#include "diag/diag.h"
#include "gfx/d3d12_xs.h"
#include "gfx/gfx_abi.h"
#include "gfx/gfx_auditor.h"
#include "gfx/vk_nvperf.h"
#include "gfx/vk_pipeline_types.h"
#include "os/env.h"

namespace host::gfx {

namespace {

const char* env(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v && *v ? v : nullptr;
}

[[noreturn]] void bad_value(const char* name, const char* v, const char* want) {
    char msg[320];
    std::snprintf(msg, sizeof msg, "%s='%s' is not %s", name, v, want);
    stop_loudly(msg, 0);
}

void flag(const char* name, bool& out) {
    const char* v = env(name);
    if (!v)
        return;
    if (diag::cfg::parse_bool(v, out) != diag::cfg::Error::none)
        bad_value(name, v, "1/true/on/yes or 0/false/off/no");
}

template <typename T> void number(const char* name, T& out, int base = 10) {
    const char* v = env(name);
    if (!v)
        return;
    std::string_view s(v);
    if (base == 16 && (s.starts_with("0x") || s.starts_with("0X")))
        s.remove_prefix(2);
    T n{};
    const auto [end, err] = std::from_chars(s.data(), s.data() + s.size(), n, base);
    if (err != std::errc{} || end != s.data() + s.size())
        bad_value(name, v, base == 16 ? "a hexadecimal number" : "a number");
    out = n;
}

void text(const char* name, std::string& out) {
    if (const char* v = env(name))
        out = v;
}

std::string_view trim_ascii(std::string_view s) noexcept {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front())))
        s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())))
        s.remove_suffix(1);
    return s;
}

bool parse_u64_token(std::string_view tok, uint64_t& out) noexcept {
    tok = trim_ascii(tok);
    if (tok.empty())
        return false;
    int base = 10;
    if (tok.starts_with("0x") || tok.starts_with("0X")) {
        base = 16;
        tok.remove_prefix(2);
    }
    if (tok.empty())
        return false;
    uint64_t val = 0;
    const auto [end, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), val, base);
    if (ec != std::errc{} || end != tok.data() + tok.size())
        return false;
    out = val;
    return true;
}

WindowMode window_mode_from_env() {
    bool headless = false, hidden = false;
    flag("GFX_HEADLESS", headless);
    if (headless)
        return WindowMode::Headless;
    const char* drv = env("SDL_VIDEODRIVER");
    if (drv && (!std::strcmp(drv, "offscreen") || !std::strcmp(drv, "dummy")))
        return WindowMode::Headless;
    if (!os::has_display_session())
        return WindowMode::Headless;
    flag("GFX_WINDOW_HIDDEN", hidden);
    return hidden ? WindowMode::Hidden : WindowMode::Visible;
}

// Settings of the TSV profiler the GPU timeline replaced, and what took their place.
constexpr const char* kRetired[][2] = {
    {"GFX_FRAME_PROFILE_OUT", "VKX_TIMELINE=default,gpu_op (the run's timeline/*.tlb)"},
    {"GFX_FRAME_PROFILE_FRAMES", "VKX_TIMELINE_FRAMES"},
    {"GFX_FRAME_PROFILE_ROWS",
     "GFX_GPU_OP (lists, compute-drain, barriers, no-indirect-args); chain: channel submit; memory: channel memory"},
    {"GFX_FRAME_PROFILE_SHADER_SET", "GFX_GPU_OP_SHADERS"},
};

// Option words compare without regard to ASCII case.
bool same_word(const char* a, const char* b) {
    for (; *a && *b; ++a, ++b)
        if (std::tolower(static_cast<unsigned char>(*a)) != std::tolower(static_cast<unsigned char>(*b)))
            return false;
    return *a == *b;
}

// A diagnostic mode, in any case: 0/off/false/no, 1/on/true/yes/warn, or stop (`allow_stop`). Unset: nullopt.
enum class Mode : uint8_t { Off, Warn, Stop };
std::optional<Mode> mode(const char* name, bool allow_stop) {
    const char* v = env(name);
    if (!v)
        return std::nullopt;
    for (const char* off : {"0", "off", "false", "no"})
        if (same_word(v, off))
            return Mode::Off;
    for (const char* on : {"1", "on", "true", "yes", "warn"})
        if (same_word(v, on))
            return Mode::Warn;
    if (allow_stop && same_word(v, "stop"))
        return Mode::Stop;
    bad_value(name, v,
              allow_stop ? "0/off/false/no, 1/on/true/yes/warn or stop" : "0/off/false/no or 1/on/true/yes/warn");
}

// ---------------------------------------------------------------- the variables a host delegates (diagnosis)
// The graphics layer's own variables, which a host that builds the rest of the config from its own settings still
// lets this file read (host::app: kGfxPassthrough and the GFX_CAPTURE_ prefix, plus GFX_HEADLESS, GFX_VK_DEVICE and
// GFX_DLSS_FEATURE_DIR): the device's choice and window, checks, captures, dumps, profiles and
// counters, and the few performance and PGO switches no host setting owns.

void delegated_device_and_display(VkBackendConfig& c) {
    if (c.window_mode == WindowMode::Auto)
        c.window_mode = window_mode_from_env();
    flag("GFX_VK_SYNCVAL", c.enable_sync_validation);
    if (c.enable_sync_validation)
        c.enable_validation = true;
    bool validation = true;
    flag("GFX_VK_VALIDATION", validation);
    c.enable_validation = c.enable_validation && validation; // the variable can only turn validation off
    if (!c.enable_validation)
        c.enable_sync_validation = false;
    if (const char* v = env("GFX_VK_DEVICE"))
        c.device.name = same_word(v, "auto") ? std::string() : std::string(v);
    flag("GFX_PRESENT_METERING", c.display.present_metering);
    flag("GFX_REBAR_PREFAULT", c.memory_rebar_prefault);
    flag("GFX_FG_PACING", c.display.fg_pacing);
    flag("GFX_DLSS_HUDLESS", c.display.dlss_hudless);
    flag("GFX_DLSS_RR_PRETRANSP", c.display.dlss_rr_pretransp);
    text("GFX_DUMP_FRAMES_DIR", c.display.dump_frames_dir);
    if (env("GFX_DUMP_FRAMES_EVERY")) {
        number("GFX_DUMP_FRAMES_EVERY", c.display.dump_frames_every);
        c.display.dump_frames_every_set = true;
    }
    if (c.dlss_feature_dir.empty()) {
        text("VKX_DLSS_FEATURE_DIR", c.dlss_feature_dir);
        text("GFX_DLSS_FEATURE_DIR", c.dlss_feature_dir);
    }
    if (c.dlss_nr_dll_path.empty())
        text("VKX_DLSSNR_DLL", c.dlss_nr_dll_path);
    if (c.dlss_data_dir.empty())
        text("GFX_DLSS_DATA_DIR", c.dlss_data_dir);
}

void delegated_perf(PerfConfig& p) {
    number("GFX_DETILE_FIXUP_MAX_COLD_VIEWS", p.detile_fixup_max_cold_views);
}

void delegated_pgo(PgoConfig& p) {
    number("GFX_PGO_ADMIT_THRESHOLD", p.admit_threshold);
    flag("GFX_PGO_LOG_STAGES", p.log_stages);
}

void delegated_diagnosis(VkBackendConfig& c) {
    DiagConfig& d = c.diag;
    flag("GFX_DEBUG_LABELS", d.debug_labels);
    if (const auto m = mode("GFX_CHECK_INVARIANTS", true))
        d.check_invariants = *m == Mode::Stop   ? InvariantsMode::Stop
                             : *m == Mode::Warn ? InvariantsMode::Warn
                                                : InvariantsMode::Off;
    if (const auto m = mode("GFX_CHECK_BINDLESS_UAF", true)) {
        d.bindless_check_auto = false;
        d.bindless_check = *m == Mode::Stop   ? BindlessCheckMode::Stop
                           : *m == Mode::Warn ? BindlessCheckMode::Warn
                                              : BindlessCheckMode::Off;
    }
    if (env("GFX_CHECK_BINDLESS_QUARANTINE")) {
        number("GFX_CHECK_BINDLESS_QUARANTINE", d.bindless_quarantine_serials);
        d.bindless_quarantine_explicit = true;
    }
    if (env("GFX_CHECK_DETILE_INTERVAL")) {
        number("GFX_CHECK_DETILE_INTERVAL", d.detile_spot_check_interval);
        d.detile_spot_check_explicit = true;
    }
    flag("GFX_LOG_ADDRESS_VIEWS", d.log_address_views);
    number("GFX_STOP_ON_MIP_UNDERFILL", d.stop_on_mip_underfill);
    text("GFX_LOG_PLACED_CENSUS", d.placed_census_path);
    flag("GFX_MAP_SYNC", d.map_sync);
    flag("GFX_INDIRECT_SENTINEL", d.indirect_sentinel);
    number("GFX_INDIRECT_SENTINEL_MAX_GROUPS", d.indirect_sentinel_max_groups);
    number("GFX_INDIRECT_SENTINEL_MAX_DRAW", d.indirect_sentinel_max_draw);
    if (const char* mw = env("GFX_MEM_WATCH")) {
        std::string err;
        if (!parse_mem_watch_spec(mw, d.mem_watch_ranges, &err))
            bad_value("GFX_MEM_WATCH", mw, err.c_str());
    }
    number("GFX_DEVICE_LOSS_GRACE_S", d.device_loss_grace_s);
    flag("GFX_FAULT_HISTORY", c.fault.history);
    flag("GFX_FAULT_CHECKPOINTS", c.fault.checkpoints);
    flag("GFX_FAULT_STOP_PREMATURE", c.fault.stop_premature);
    const bool checking = c.use_explicit_memory_options ? c.memory.write_guard : c.memory_write_guard;
    if (checking)
        c.fault.compact = true;

    ProfileConfig& p = c.profile;
    flag("GFX_GPU_BRACKETS", p.gpu_brackets);
    number("GFX_STUTTER_THRESHOLD_US", p.stutter_threshold_us);
    text("GFX_GPU_OP", p.gpu_op);
    text("GFX_GPU_OP_SHADERS", p.gpu_op_shaders);
    for (const auto& [var, use] : kRetired)
        if (env(var))
            DIAG(gpu_profile_config, "var=%s use=\"%s\"", var, use);

    const char* nv = env("GFX_NVPERF");
    const char* nv_dir = env("GFX_NVPERF_DIR");
    if (nv)
        c.nvperf = parse_nvperf_request(nv, env("GFX_NVPERF_METRICS"), env("GFX_NVPERF_INTERVAL_US"),
                                        nv_dir ? nv_dir : c.nvperf.dir.c_str());
    else if (nv_dir)
        c.nvperf.dir = nv_dir;

    // Diag-1: Graphics texture, mip-streaming, descriptor, targeted frame dump & backbuffer health auditor.
    const bool any_auditor_env = env("GFX_DUMP_TEXTURES_FRAME") || env("GFX_DUMP_TEXTURES_DIR") ||
                                 env("GFX_AUDIT_TEXTURES") || env("GFX_AUDIT_MIP_STALL_FRAMES") ||
                                 env("GFX_AUDIT_MIP_STALL_MS") || env("GFX_DUMP_FRAMES_AT") ||
                                 env("GFX_CHECK_FRAME_HEALTH") || env("GFX_CHECK_FRAME_HEALTH_EVERY") ||
                                 env("GFX_CHECK_FRAME_HEALTH_MAGENTA_MIN");
    if (any_auditor_env) {
        GfxAuditorConfig aud = GfxAuditor::instance().config();
        text("GFX_DUMP_TEXTURES_FRAME", aud.dump_textures_frame_spec);
        text("GFX_DUMP_TEXTURES_DIR", aud.dump_textures_dir);
        if (env("GFX_AUDIT_TEXTURES")) {
            flag("GFX_AUDIT_TEXTURES", aud.audit_textures);
            aud.audit_textures_explicit = true;
        }
        number("GFX_AUDIT_MIP_STALL_FRAMES", aud.mip_stall_presents);
        number("GFX_AUDIT_MIP_STALL_MS", aud.mip_stall_min_ms);
        text("GFX_DUMP_FRAMES_AT", aud.dump_frames_at_spec);
        flag("GFX_CHECK_FRAME_HEALTH", aud.check_frame_health);
        number("GFX_CHECK_FRAME_HEALTH_EVERY", aud.check_frame_health_every);
        number("GFX_CHECK_FRAME_HEALTH_MAGENTA_MIN", aud.magenta_pixel_threshold);
        GfxAuditor::instance().configure(aud);
    }
}

// ---------------------------------------------------------------- the variables a host owns as its own settings
// (host::app: kSettings, each mapped by apply_gfx). Read only for standalone tools and tests.

void owned_device_and_display(VkBackendConfig& c) {
    flag("GFX_TRANSFER_QUEUE_FAMILY", c.device.transfer_queue_family);
    if (env("GFX_VK_QUEUES")) {
        number("GFX_VK_QUEUES", c.device.vk_queue_count);
        c.device.vk_queue_count_explicit = true;
    }
    flag("GFX_VRS", c.device.enable_vrs);
    if (env("GFX_VSYNC")) {
        bool on = false;
        flag("GFX_VSYNC", on);
        c.display.vsync = on ? VsyncMode::On : VsyncMode::Off;
    }
    if (const char* v = env("GFX_HDR")) {
        if (same_word(v, "on") || same_word(v, "1") || same_word(v, "true"))
            c.display.hdr_mode = HdrMode::On;
        else if (same_word(v, "off") || same_word(v, "0") || same_word(v, "false"))
            c.display.hdr_mode = HdrMode::Off;
        else if (same_word(v, "auto"))
            c.display.hdr_mode = HdrMode::Auto;
        else
            bad_value("GFX_HDR", v, "auto, on, or off");
    }
    if (const char* v = env("GFX_LOW_LATENCY")) {
        if (same_word(v, "boost") || same_word(v, "2"))
            c.display.low_latency = LowLatencyMode::Boost;
        else if (same_word(v, "on") || same_word(v, "1") || same_word(v, "true"))
            c.display.low_latency = LowLatencyMode::On;
        else if (same_word(v, "off") || same_word(v, "0") || same_word(v, "false"))
            c.display.low_latency = LowLatencyMode::Off;
        else
            bad_value("GFX_LOW_LATENCY", v, "off, on, or boost");
    }
    flag("GFX_FULLSCREEN", c.display.fullscreen);
}

void owned_perf(PerfConfig& p) {
    if (const char* v = env("GFX_XLAT_FAST_MATH")) {
        if (std::strlen(v) != 1 || v[0] < '0' || v[0] > '2')
            bad_value("GFX_XLAT_FAST_MATH", v, "0, 1, or 2");
        p.xlat_fast_math = uint8_t(v[0] - '0');
    }
    flag("GFX_PGO_USER_DATA_CONST", p.pgo_user_data_const);
}

void owned_pgo(PgoConfig& p) {
    flag("GFX_PGO_SPECIALIZE", p.specialize);
    flag("GFX_PGO_RESTORE_ONLY", p.restore_only);
    flag("GFX_PGO_ONLINE_ADMIT", p.online_admit);
    text("GFX_PGO_WITNESS_IN", p.witness_in);
    text("GFX_PGO_WITNESS_OUT", p.witness_out);
}

void owned_diagnosis(VkBackendConfig& c) {
    DiagConfig& d = c.diag;
    if (const char* v = env("GFX_BREADCRUMBS")) {
        if (!std::strcmp(v, "full"))
            d.breadcrumb_mode = BreadcrumbMode::Full;
        else if (!std::strcmp(v, "list"))
            d.breadcrumb_mode = BreadcrumbMode::List;
        else if (!std::strcmp(v, "off"))
            d.breadcrumb_mode = BreadcrumbMode::Off;
        else
            bad_value("GFX_BREADCRUMBS", v, "full, list or off");
    }
    flag("VKX_BVH_ANNOUNCE_LOG", d.bvh_announce_log);
    flag("GFX_CONSERVATIVE_BARRIERS", d.conservative_barriers);
    text("VKX_TIMELINE_FRAMES", c.profile.gpu_op_frames); // a host maps its timeline_frames setting itself
    if (env("GFX_GPU_WAIT_LIMIT_S")) // the memory component reads the limit itself (memory/gpu_wait.h)
        d.grace_follows_wait_limit = true;
    // The overrides once: a config that already carries an override snapshot (the provider's, applied by
    // apply_translation_overrides, or a test's own) keeps it, so its digests stay the ones the provider keys pipelines
    // with. GFX_SHADER_OVERRIDE_DIR=off or none is no folder (built-ins only), as the host's setting reads it.
    if (!d.shader_override && d.shader_override_digests.empty()) {
        const char* ov = env("GFX_SHADER_OVERRIDE_DIR");
        populate_shader_override_hashes(d, ov && !same_word(ov, "off") && !same_word(ov, "none") ? ov : "");
    }
}

// A malformed capture setting turns the capture off (it names the variable), as an unarmed capture did before.
bool capture(FrameCaptureConfig& cfg) {
    const char* dir = env("GFX_CAPTURE_DIR");
    if (!dir)
        return true;
    cfg.dir = dir;
    text("GFX_CAPTURE_FRAME", cfg.frame_spec);
    number("GFX_CAPTURE_MIN_DIM", cfg.min_dim);
    if (const char* s = env("GFX_CAPTURE_MAX_MB"))
        cfg.max_staging_bytes = uint64_t(std::strtoull(s, nullptr, 10)) * 1024ull * 1024ull;
    number("GFX_CAPTURE_MAX_SLICES", cfg.max_slices);
    number("GFX_CAPTURE_RAW", cfg.raw_mode);
    flag("GFX_CAPTURE_INCLUDE_UINT", cfg.include_uint);
    if (const char* v = env("GFX_CAPTURE_SHADER")) {
        std::string_view hashes(v);
        cfg.focus_shader = 0;
        cfg.focus_shaders.clear();
        for (;;) {
            const size_t comma = hashes.find(',');
            auto token = hashes.substr(0, comma);
            if (token.starts_with("0x") || token.starts_with("0X"))
                token.remove_prefix(2);
            uint64_t hash = 0;
            const auto [ptr, err] = std::from_chars(token.data(), token.data() + token.size(), hash, 16);
            if (err != std::errc{} || ptr != token.data() + token.size() || !hash) {
                char q[256];
                DIAG(gfx_capture_config, "var=GFX_CAPTURE_SHADER text=%s", diag::quote(q, sizeof q, v));
                return false;
            }
            if (!cfg.focus_shader)
                cfg.focus_shader = hash;
            cfg.focus_shaders.push_back(hash);
            if (comma == hashes.npos)
                break;
            hashes.remove_prefix(comma + 1);
        }
    }
    if (const char* v = env("GFX_CAPTURE_CULL_DRAWS")) {
        std::string_view hashes(v);
        cfg.cull_draws.clear();
        for (;;) {
            const size_t comma = hashes.find(',');
            auto token = hashes.substr(0, comma);
            if (token.starts_with("0x") || token.starts_with("0X"))
                token.remove_prefix(2);
            uint64_t hash = 0;
            const auto [ptr, err] = std::from_chars(token.data(), token.data() + token.size(), hash, 16);
            if (err != std::errc{} || ptr != token.data() + token.size() || !hash) {
                char q[256];
                DIAG(gfx_capture_config, "var=GFX_CAPTURE_CULL_DRAWS text=%s", diag::quote(q, sizeof q, v));
                return false;
            }
            cfg.cull_draws.push_back(hash);
            if (comma == hashes.npos)
                break;
            hashes.remove_prefix(comma + 1);
        }
    }
    if (const char* v = env("GFX_CAPTURE_CULL_REFS")) {
        auto& r = cfg.refs;
        char extra;
        if (std::sscanf(v, "%u.%u:%u.%u:%u:%x:%u%c", &r.table, &r.slot, &r.param, &r.word, &r.stride, &r.mask, &r.mib,
                        &extra) != 7 ||
            !r.mib) {
            char q[256];
            DIAG(gfx_capture_config, "var=GFX_CAPTURE_CULL_REFS text=%s", diag::quote(q, sizeof q, v));
            return false;
        }
    }
    if (const char* v = env("GFX_CAPTURE_CULL_REF_OP")) {
        const std::string_view token(v);
        const char* const last = token.data() + token.size();
        const auto [end, err] = std::from_chars(token.data(), last, cfg.ref_op);
        if (err != std::errc{} || end != last || !cfg.refs.mib) {
            char q[256];
            DIAG(gfx_capture_config, "var=GFX_CAPTURE_CULL_REF_OP text=%s", diag::quote(q, sizeof q, v));
            return false;
        }
    }
    // GFX_CAPTURE_INDEX_LOOKUP=<table param>:<slot>:<count>[:<constants param>.<constant>]
    if (const char* s = env("GFX_CAPTURE_INDEX_LOOKUP")) {
        unsigned t = 0, sl = 0, n = 0, p = 0, k = 0;
        const int got = std::sscanf(s, "%u:%u:%u:%u.%u", &t, &sl, &n, &p, &k);
        if (got >= 3 && n) {
            cfg.index_table = t, cfg.index_slot = sl, cfg.index_count = n;
            if (got == 5)
                cfg.index_param = int32_t(p), cfg.index_const = k;
        } else {
            char q[256];
            DIAG(gfx_capture_config, "var=GFX_CAPTURE_INDEX_LOOKUP text=%s", diag::quote(q, sizeof q, s));
        }
    }
    // GFX_CAPTURE_WATCH=<width>x<height>:<x>,<y>[:<radius>[,<vertical radius>]]
    flag("GFX_CAPTURE_WATCH_DRAWS", cfg.watch_draws);
    if (const char* s = env("GFX_CAPTURE_WATCH")) {
        if (!cfg.parse_watch(s)) {
            char q[256];
            DIAG(gfx_capture_config, "var=GFX_CAPTURE_WATCH text=%s", diag::quote(q, sizeof q, s));
        }
    }
    if (const char* s = env("GFX_CAPTURE_RTV_ROWS")) {
        unsigned w, h, slot, step;
        if (std::sscanf(s, "%ux%u:%u:%u", &w, &h, &slot, &step) != 4 || !w || !h || slot >= 8 || !step) {
            char q[256];
            DIAG(gfx_capture_config, "var=GFX_CAPTURE_RTV_ROWS text=%s", diag::quote(q, sizeof q, s));
            return false;
        }
        cfg.rows_w = w;
        cfg.rows_h = h;
        cfg.rows_slot = slot;
        cfg.row_step = step;
    }
    if (const char* s = env("GFX_CAPTURE_INDEX_SOURCES"))
        cfg.index_sources = std::strtoull(s, nullptr, 0);
    flag("GFX_CAPTURE_SURVEY", cfg.survey);
    number("GFX_CAPTURE_SURVEY_MAX_BYTES", cfg.survey_max_bytes);
    flag("GFX_CAPTURE_PACKET", cfg.dispatch_packet);
    if (const char* s = env("GFX_CAPTURE_PACKET_MAX"))
        cfg.packet_max_dispatches = std::max<uint32_t>(1u, uint32_t(std::strtoul(s, nullptr, 10)));
    number("GFX_CAPTURE_PACKET_OP", cfg.packet_op);
    number("GFX_CAPTURE_PACKET_TRIGGER", cfg.packet_trigger);
    if (cfg.packet_trigger) {
        cfg.dispatch_packet = true;
        if (!env("GFX_CAPTURE_FRAME"))
            cfg.frame_spec.clear(); // armed only by triggers
    }
    if (cfg.survey || cfg.dispatch_packet)
        cfg.capture_images = false;
    flag("GFX_CAPTURE_IMAGES", cfg.capture_images);
    return true;
}

} // namespace

bool parse_mem_watch_spec(std::string_view spec, std::vector<memory::MemWatchRange>& out, std::string* err) {
    out.clear();
    spec = trim_ascii(spec);
    if (spec.empty())
        return true;

    std::vector<memory::MemWatchRange> parsed;
    size_t pos = 0;
    while (pos <= spec.size()) {
        const size_t comma = spec.find(',', pos);
        const std::string_view item =
            trim_ascii(comma == std::string_view::npos ? spec.substr(pos) : spec.substr(pos, comma - pos));
        if (item.empty()) {
            if (err)
                *err = "a comma-separated list of 0xADDR, 0xADDR+0xSIZE, or 0xLO-0xHI (empty entry)";
            return false;
        }
        if (parsed.size() >= memory::kMaxMemWatchRanges) {
            if (err)
                *err = "at most 4 comma-separated ranges";
            return false;
        }
        const size_t plus = item.find('+');
        const size_t dash = item.find('-');
        if (plus != std::string_view::npos && dash != std::string_view::npos) {
            if (err)
                *err = "0xADDR, 0xADDR+0xSIZE, or 0xLO-0xHI (cannot combine '+' and '-')";
            return false;
        }
        uint64_t lo = 0, hi = 0;
        if (plus != std::string_view::npos) {
            uint64_t size = 0;
            if (!parse_u64_token(item.substr(0, plus), lo) || !parse_u64_token(item.substr(plus + 1), size) ||
                lo == 0 || size == 0 || size > UINT64_MAX - lo) {
                if (err)
                    *err = "0xADDR+0xSIZE with non-zero address, non-zero size, and no overflow";
                return false;
            }
            hi = lo + size;
        } else if (dash != std::string_view::npos) {
            if (!parse_u64_token(item.substr(0, dash), lo) || !parse_u64_token(item.substr(dash + 1), hi) || lo == 0 ||
                lo >= hi) {
                if (err)
                    *err = "0xLO-0xHI with 0 < lo < hi";
                return false;
            }
        } else {
            if (!parse_u64_token(item, lo) || lo == 0 || lo == UINT64_MAX) {
                if (err)
                    *err = "a non-zero address (0xADDR, 0xADDR+0xSIZE, or 0xLO-0xHI)";
                return false;
            }
            hi = lo + 1ull;
        }
        parsed.push_back({lo, hi});
        if (comma == std::string_view::npos)
            break;
        pos = comma + 1;
    }
    out = std::move(parsed);
    return true;
}

void apply_standalone_diag_env(VkBackendConfig& cfg) {
    delegated_device_and_display(cfg);
    delegated_perf(cfg.perf);
    delegated_pgo(cfg.pgo);
    delegated_diagnosis(cfg);
    FrameCaptureConfig cap = cfg.capture;
    if (capture(cap))
        cfg.capture = std::move(cap);
}

void apply_standalone_diag_env(GfxRuntimeConfig& cfg) {
    flag("GFX_DISPLAY_FLIP_WAIT_GPU", cfg.pacing.wait_gpu_on_display_flip);
    apply_standalone_diag_env(cfg.vk);
}

void apply_standalone_env(VkBackendConfig& cfg) {
    if (!cfg.read_standalone_env)
        return;
    cfg.read_standalone_env = false; // applied: a later initialize() of this config does not apply it again
    apply_standalone_diag_env(cfg);
    owned_device_and_display(cfg);
    owned_perf(cfg.perf);
    owned_pgo(cfg.pgo);
    owned_diagnosis(cfg);
}

void apply_standalone_env(GfxRuntimeConfig& cfg) {
    if (!cfg.vk.read_standalone_env)
        return;
    flag("GFX_DISPLAY_FLIP_WAIT_GPU", cfg.pacing.wait_gpu_on_display_flip);
    flag("GFX_NATIVE_DISPLAY_MODE", cfg.pacing.native_display_mode);
    apply_standalone_env(cfg.vk);
    cfg.pacing.aim_at_refreshes = (cfg.vk.display.vsync != VsyncMode::Off);
}

bool prefer_wayland_for_hdr(HdrMode mode) noexcept {
    return mode == HdrMode::On && env("WAYLAND_DISPLAY");
}

bool standalone_env_flag(const VkBackendConfig& cfg, const char* name, bool configured) {
    bool v = configured;
    if (cfg.read_standalone_env)
        flag(name, v);
    return v;
}

void apply_anti_lag_pacer_env(VkBackendConfig& cfg) {
    const char* v = env("GFX_ANTI_LAG_PACER");
    if (!v)
        return;
    if (same_word(v, "off") || same_word(v, "0")) {
        cfg.anti_lag = false;
        return;
    }
    if (same_word(v, "auto"))
        cfg.anti_lag_pacer = AntiLagPacer::Auto;
    else if (same_word(v, "driver"))
        cfg.anti_lag_pacer = AntiLagPacer::Driver;
    else if (same_word(v, "vkx"))
        cfg.anti_lag_pacer = AntiLagPacer::Vkx;
    else
        bad_value("GFX_ANTI_LAG_PACER", v, "auto, driver, vkx, or off");
    cfg.anti_lag = true;
}

bool mesa_wsi_debug_set() noexcept {
    const char* v = std::getenv("MESA_VK_WSI_DEBUG");
    return v && *v;
}

void use_mesa_wsi_copy_path() noexcept {
    setenv("MESA_VK_WSI_DEBUG", "buffer", 1);
}

} // namespace host::gfx
