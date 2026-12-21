// The C ABI's performance HUD (0.19): the shared port's HUD feed (app/src/perf_hud_feed.cpp) without its mod overlay.
// The level and corner come from vkx_start, F9 on vkx's window steps the level (off, bar, fps, frame, full, off), and
// the HUD is drawn on the presented picture only, never in a frame the game reads back. With it, at any level, a
// one-line notice while the driver compiles pipelines (the full level names them in its panel instead; under the bar
// it sits below the strip). F10 opens the settings menu over it (settings_menu.h); its overlay rows are the same
// level and corner.
#include "vkx.h"
#include "vkx_hud.h"
#include "vkx_ui.h"
#include "host_notice.h"
#include "settings_menu.h"

#include "diag/timeline.h"
#include "gfx/d3d12_xs.h"
#include "gfx/perf_hud.h"
#include "gfx/vk_backend.h"
#include "os/self.h"
#include "runlog.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>
#include <memory>
#include <string>

namespace {

namespace tl = diag::tl;
using host::gfx::PerfHud;
using host::gfx::PerfHudLevel;
using host::gfx::PerfHudStats;

std::atomic<uint8_t> g_level{uint8_t(PerfHudLevel::Off)};
std::atomic<uint8_t> g_corner{uint8_t(host::gfx::PerfHudCorner::TopLeft)};
std::atomic<std::shared_ptr<const std::string>> g_menu;
std::atomic<bool> g_menu_visible{false};
std::atomic<uint64_t> g_drawn{0}; // presents the HUD put quads on
std::atomic<bool> g_notice_on{true};
std::atomic<uint32_t> g_transparency{10};
std::atomic<uint64_t> g_notice_presents{0};
std::atomic<uint32_t> g_compiling{0};
// The host's file reads (vkx_hud_storage); io stays unknown until the first push.
std::atomic<uint64_t> g_io_bytes{PerfHudStats::kUnknown};
std::atomic<uint64_t> g_cache_limit{0}, g_cache_used{0}, g_cache_hits{0}, g_cache_misses{0}, g_cache_hit_bytes{0};
constexpr uint64_t kNoticeLingerNs = 2'000'000'000ull; // the notice stays this long after the last compile
// The host's line (vkx_notice_show): set on any thread, read by the presenting thread.
std::mutex g_host_notice_mu;
vkx::HostNotice g_host_notice;

// The presenting thread's: whether the driver is compiling, as the notice shows it.
struct Compiles {
    uint64_t last_finished = 0, base = 0, active_ns = 0;
    bool seen = false, showing = false;
    uint32_t in_flight = 0;
    uint64_t done = 0; // finished since the notice came up

    void look(uint64_t now) {
        uint64_t finished = 0;
        vkx_pipeline_compiles(&in_flight, &finished);
        const bool moved = in_flight > 0 || (seen && finished != last_finished);
        if (moved) {
            if (!showing)
                base = seen ? last_finished : finished;
            showing = true;
            active_ns = now;
        } else if (showing && now - active_ns >= kNoticeLingerNs) {
            showing = false;
        }
        last_finished = finished;
        seen = true;
        done = finished - base;
    }
};

// Where the frame goes, from the ledger's rows written since the last look (diag/timeline.h LedgerTotals). vkx opens
// no run folder, so the ledger has no rows and these stay unknown unless a host opens one.
struct LedgerMeans {
    tl::LedgerTotals last;
    bool have_last = false;
    uint32_t sim = 0, render_record = 0, gpu_busy = 0;
    float game_ms = -1, render_ms = -1, submit_ms = -1, gpu_ms = -1, pacing_ms = -1;

    void look() {
        tl::LedgerTotals now;
        if (!tl::ledger_totals(&now))
            return;
        if (!sim)
            sim = tl::ledger_column_id("g_sim_us");
        if (!render_record)
            render_record = tl::ledger_column_id("g_render_record_us");
        if (!gpu_busy)
            gpu_busy = tl::ledger_column_id("gpu_busy_us");
        if (have_last && now.rows > last.rows) {
            const double rows = double(now.rows - last.rows);
            auto column_ms = [&](uint32_t id, float before) {
                const uint64_t n = id ? now.col_rows[id] - last.col_rows[id] : 0;
                return n ? float(double(now.col[id] - last.col[id]) / double(n) * 1e-3) : before;
            };
            auto bucket_ms = [&](tl::Bucket b) {
                return float(double(now.bucket_ns[size_t(b)] - last.bucket_ns[size_t(b)]) / rows * 1e-6);
            };
            game_ms = column_ms(sim, game_ms);
            render_ms = column_ms(render_record, render_ms);
            gpu_ms = column_ms(gpu_busy, gpu_ms);
            submit_ms = bucket_ms(tl::Bucket::close) + bucket_ms(tl::Bucket::submit) + bucket_ms(tl::Bucket::flush);
            pacing_ms = bucket_ms(tl::Bucket::pacing);
        }
        if (!have_last || now.rows > last.rows) {
            last = now;
            have_last = true;
        }
    }
};

// The presenting thread's: the HUD, and what it reads less often than every frame.
struct Feed {
    PerfHud hud;
    LedgerMeans ledger;
    uint64_t detail_ns = 0, ram_ns = 0;
    uint64_t ram_bytes = 0, pipelines = PerfHudStats::kUnknown, pipelines_built = PerfHudStats::kUnknown;
};

uint64_t now_ns() {
    return uint64_t(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

// ================================================================== F10 settings menu
// One menu of pages (settings_menu.h): the window thread changes it, the presenting thread draws it over the F9
// overlay. Its rows come from the launcher's description of the run (NATIV64_INGAME_MENU); the cheats, when the host
// registers them (vkx_menu_host_page), are a page the host draws and drives. (Ported from King Crimson's menu.)
namespace settings_ui {

namespace sm = vkx::settings_menu;

std::atomic<bool> g_menu_open{false};
sm::Menu g_menu_state; // the window thread changes it, the presenting thread reads it: guarded by g_menu_mu
bool g_ready = false;  // g_menu_state built (guarded by g_menu_mu)
std::mutex g_menu_mu;
host::gfx::VkDeviceContext* g_dev = nullptr;
const char* g_generator = nullptr; // the row that runs the generator the run started with, if any

// The host's page (the cheats): set once by vkx_menu_host_page.
std::atomic<VkxMenuPageOpen> g_host_open{nullptr};
std::atomic<VkxMenuPageKey> g_host_key{nullptr};
// 0.53: the host's typed text, whether it asked for text, and whether its page is shown.
std::atomic<VkxMenuPageText> g_host_text{nullptr};
std::atomic<bool> g_text_wanted{false};
std::atomic<bool> g_host_shown{false};
std::string g_host_title; // written before g_host_key is stored

constexpr const char* kLevels[] = {"off", "fps", "frame", "full", "bar"};                       // VKX_HUD_* order
constexpr uint8_t kLastLevel = uint8_t(std::size(kLevels) - 1);
static_assert(std::size(kLevels) == host::gfx::kPerfHudLevels && kLastLevel == VKX_HUD_BAR);
constexpr const char* kCorners[] = {"top-left", "top-right", "bottom-left", "bottom-right"}; // VKX_HUD_* order

int index_of(const char* const* names, size_t n, std::string_view v) {
    for (size_t i = 0; i < n; ++i)
        if (v == names[i])
            return int(i);
    return -1;
}

// The overlay rows follow the HUD's state, whoever set it (F9, vkx_hud, this menu).
void follow_overlay_locked() {
    if (sm::Row* r = g_menu_state.row("NATIV64_VKX_HUD")) {
        const int i = sm::find(*r, kLevels[std::min(g_level.load(std::memory_order_acquire), kLastLevel)]);
        if (i >= 0)
            r->at = i;
    }
}

// Rows without the launcher's description: the overlay's, which vkx owns.
std::vector<sm::Page> fallback_pages() {
    sm::Page p;
    p.id = "display";
    p.label = "Display";
    // In F9's order.
    sm::Row level{"NATIV64_VKX_HUD", "Performance overlay", {{"off", "Off"}, {"fps", "FPS"}, {"bar", "Top bar"},
                                                              {"frame", "Frame timing"}, {"full", "Full"}}};
    sm::Row corner{"NATIV64_VKX_HUD_CORNER", "Overlay corner", {{"top-left", "Top left"}, {"top-right", "Top right"},
                                                                 {"bottom-left", "Bottom left"},
                                                                 {"bottom-right", "Bottom right"}}};
    p.rows = {level, corner};
    return {p};
}

void menu_init_locked() {
    if (g_ready)
        return;
    g_ready = true;
    sm::Menu& m = g_menu_state;
    std::string why;
    bool from_launcher = false;
    if (const char* path = std::getenv("NATIV64_INGAME_MENU"); path && *path) {
        if (FILE* f = std::fopen(path, "rb")) {
            std::string text;
            char buf[4096];
            for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;)
                text.append(buf, n);
            std::fclose(f);
            from_launcher = sm::parse(text, m.pages, why);
        } else {
            why = "the menu description could not be read";
        }
    } else {
        why = "start the game from the launcher for every setting";
    }
    if (!from_launcher) {
        m.pages = fallback_pages();
        m.status = why;
        host::app::runlog_line(false, "vkx: settings menu: overlay rows only (%s)", why.c_str());
    }
    // The values the run started with: its environment where a variable sets them (the launcher's extra line wins
    // over its switches), the HUD's state for the overlay rows.
    for (sm::Page& p : m.pages)
        for (sm::Row& r : p.rows)
            if (const char* v = std::getenv(r.key.c_str()); v && r.key.rfind("NATIV64_VKX_HUD", 0) != 0)
                sm::start_at(r, v);
    if (sm::Row* r = m.row("NATIV64_VKX_HUD")) {
        // A launcher from before the bar describes the row without it; F9 reaches the bar all the same.
        if (sm::find(*r, "bar") < 0) {
            const int off = sm::find(*r, "off");
            r->choices.insert(r->choices.begin() + (off < 0 ? 0 : off + 1), {"bar", "Top bar"});
        }
        sm::start_at(*r, kLevels[std::min(g_level.load(std::memory_order_acquire), kLastLevel)]);
        r->when = sm::When::Now;
    }
    if (sm::Row* r = m.row("NATIV64_VKX_HUD_CORNER")) {
        sm::start_at(*r, kCorners[std::min<uint8_t>(g_corner.load(std::memory_order_acquire), 3)]);
        r->when = sm::When::Now;
    }
    if (sm::Row* r = m.row("NATIV64_VKX_HUD_TRANSPARENCY")) {
        sm::start_at(*r, std::to_string(g_transparency.load(std::memory_order_acquire)));
        r->when = sm::When::Now;
    }
    // Generation pauses and resumes live, on the row of the generator that runs; every other frame generation row
    // waits for the next launch.
    g_generator = sm::generator_row(std::getenv("NATIV64_VKX_MOTION_FG"), std::getenv("NATIV64_VKX_DLSS_FG"));
    if (g_generator && g_dev && g_dev->dlss_fg_running())
        if (sm::Row* r = m.row(g_generator))
            r->when = sm::When::Now;
    if (g_host_key.load(std::memory_order_acquire))
        m.add_host_page(g_host_title);
}

// ingame.conf beside the launcher's settings (NATIV64_INGAME_CONFIG: its folder): the rows changed in this session
// put into what the file had.
bool save_locked(std::string& why) {
    const char* dir = std::getenv("NATIV64_INGAME_CONFIG");
    if (!dir || !*dir) {
        why = "no config folder (start the game from the launcher)";
        return false;
    }
    const std::string path = std::string(dir) + "/ingame.conf", tmp = path + ".tmp";
    std::string existing;
    if (FILE* f = std::fopen(path.c_str(), "rb")) {
        char buf[4096];
        for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;)
            existing.append(buf, n);
        std::fclose(f);
    }
    const std::string text = g_menu_state.merged(existing);
    FILE* f = std::fopen(tmp.c_str(), "w");
    if (!f) {
        why = "cannot write " + path;
        return false;
    }
    const bool ok = std::fwrite(text.data(), 1, text.size(), f) == text.size() && std::fflush(f) == 0;
    std::fclose(f);
    if (!ok || std::rename(tmp.c_str(), path.c_str()) != 0) {
        why = "cannot write " + path;
        return false;
    }
    g_menu_state.saved();
    return true;
}

void apply_live_locked(const sm::Row& r) {
    const std::string& v = r.value();
    if (r.key == "NATIV64_VKX_HUD") {
        if (const int i = index_of(kLevels, std::size(kLevels), v); i >= 0) {
            g_level.store(uint8_t(i), std::memory_order_release);
            host::app::runlog_line(false, "vkx: performance overlay %s (F10)",
                                   host::gfx::perf_hud_level_name(PerfHudLevel(i)));
        }
    } else if (r.key == "NATIV64_VKX_HUD_CORNER") {
        if (const int i = index_of(kCorners, 4, v); i >= 0)
            g_corner.store(uint8_t(i), std::memory_order_release);
    } else if (r.key == "NATIV64_VKX_HUD_TRANSPARENCY") {
        const long t = std::strtol(v.c_str(), nullptr, 10);
        if (t >= 0 && t <= 100)
            g_transparency.store(uint32_t(t), std::memory_order_release);
    } else if (g_generator && r.key == g_generator && g_dev) {
        const bool paused = sm::generator_paused(r);
        g_dev->set_fg_user_paused(paused);
        host::app::runlog_line(false, "vkx: frame generation %s (F10)", paused ? "paused" : "resumed");
    }
}

void host_open(bool open) {
    g_host_shown.store(open, std::memory_order_release);
    if (VkxMenuPageOpen f = g_host_open.load(std::memory_order_acquire))
        f(open ? 1 : 0);
}

// `tell_host`: false when the host's page has closed itself already.
void close_menu_locked(bool tell_host = true) {
    sm::Menu& m = g_menu_state;
    if (tell_host && m.on_host_page())
        host_open(false);
    g_host_shown.store(false, std::memory_order_release);
    // Changes not applied are dropped; live ones are undone.
    const bool had = m.any_touched();
    for (const auto& [pi, ri] : m.discard())
        apply_live_locked(m.pages[size_t(pi)].rows[size_t(ri)]);
    if (had)
        m.status = "Changes not applied were discarded";
    g_menu_open.store(false, std::memory_order_release);
    host::app::runlog_line(false, "vkx: settings menu closed (%s)", m.status.c_str());
}

} // namespace settings_ui
} // namespace

extern "C" int32_t vkx_hud_storage(const VkxHudStorage* in) {
    if (!in || in->struct_size < sizeof(VkxHudStorage))
        return -1;
    g_cache_limit.store(in->cache_limit, std::memory_order_relaxed);
    g_cache_used.store(in->cache_used, std::memory_order_relaxed);
    g_cache_hits.store(in->cache_hits, std::memory_order_relaxed);
    g_cache_misses.store(in->cache_misses, std::memory_order_relaxed);
    g_cache_hit_bytes.store(in->cache_hit_bytes, std::memory_order_relaxed);
    g_io_bytes.store(in->file_bytes, std::memory_order_release);
    return 0;
}

extern "C" void vkx_set_menu_text(const char* text, uint32_t bytes) {
    if (text && bytes && bytes <= 4096) {
        g_menu.store(std::make_shared<const std::string>(text, bytes), std::memory_order_release);
        g_menu_visible.store(true, std::memory_order_release);
    } else {
        g_menu_visible.store(false, std::memory_order_release);
        g_menu.store(nullptr, std::memory_order_release);
    }
}

namespace {
std::atomic<VkxHostPictureFn> g_picture_provider{nullptr};

// The host's picture for an output of width x height, asked once per present on the presenting thread.
const host::gfx::HostPicture* host_picture(uint32_t width, uint32_t height) {
    static host::gfx::HostPicture kept;
    const VkxHostPictureFn provider = g_picture_provider.load(std::memory_order_acquire);
    if (!provider || !width || !height)
        return nullptr;
    VkxHostPicture p{};
    if (provider(width, height, &p) != 1 || !p.rgba || !p.width || !p.height || p.width > 16384 || p.height > 16384 ||
        p.rgba_len < uint64_t(p.width) * p.height * 4)
        return nullptr;
    float place[4];
    for (int i = 0; i < 4; ++i)
        place[i] = std::isfinite(p.placement[i]) ? std::clamp(p.placement[i], -1.0f, 2.0f) : 0.0f;
    if (place[2] <= 0.0f || place[3] <= 0.0f)
        return nullptr;
    kept.rgba = p.rgba;
    kept.width = p.width;
    kept.height = p.height;
    kept.generation = p.generation;
    std::copy(place, place + 4, kept.placement);
    return &kept;
}
} // namespace

extern "C" int32_t vkx_set_host_picture(VkxHostPictureFn provider) {
    g_picture_provider.store(provider, std::memory_order_release);
    return 0;
}

extern "C" void vkx_notice_show(const char* text, uint32_t duration_ms) {
    std::lock_guard<std::mutex> lk(g_host_notice_mu);
    g_host_notice.show(text, duration_ms, now_ns());
}

extern "C" int32_t vkx_menu_pad_key(uint32_t usage, int32_t down, int32_t repeat) {
    return host::gfx::push_menu_pad_key(usage, down != 0, repeat != 0) ? 0 : -1;
}

extern "C" int32_t vkx_menu_is_open(void) {
    return settings_ui::g_menu_open.load(std::memory_order_acquire) ? 1 : 0;
}

extern "C" int32_t vkx_menu_host_text(VkxMenuPageText text) {
    if (!text)
        return -1;
    VkxMenuPageText none = nullptr;
    return settings_ui::g_host_text.compare_exchange_strong(none, text, std::memory_order_acq_rel) ? 0 : -2;
}

extern "C" void vkx_menu_text_input(int32_t on) {
    settings_ui::g_text_wanted.store(on != 0, std::memory_order_release);
}

extern "C" int32_t vkx_menu_host_page(const char* title, VkxMenuPageOpen open, VkxMenuPageKey key) {
    if (!title || !*title || !open || !key)
        return -1;
    std::lock_guard<std::mutex> lk(settings_ui::g_menu_mu);
    if (settings_ui::g_host_key.load(std::memory_order_acquire))
        return -2;
    settings_ui::g_host_title = title;
    settings_ui::g_host_open.store(open, std::memory_order_release);
    settings_ui::g_host_key.store(key, std::memory_order_release);
    if (settings_ui::g_ready) // the menu was built already: the page goes last
        settings_ui::g_menu_state.add_host_page(settings_ui::g_host_title);
    return 0;
}

namespace vkx {

void hud_configure(uint32_t level, uint32_t corner, bool compile_notice, uint32_t transparency) {
    vkx_set_menu_text(nullptr, 0);
    g_transparency.store(transparency, std::memory_order_release);
    g_notice_on.store(compile_notice, std::memory_order_release);
    g_level.store(uint8_t(level <= VKX_HUD_BAR ? level : VKX_HUD_OFF), std::memory_order_release);
    g_corner.store(uint8_t(corner <= VKX_HUD_BOTTOM_RIGHT ? corner : VKX_HUD_TOP_LEFT), std::memory_order_release);
}

void hud_next_level() {
    uint8_t level = g_level.load(std::memory_order_acquire);
    while (!g_level.compare_exchange_weak(level, uint8_t(host::gfx::next_perf_hud_level(PerfHudLevel(level))),
                                          std::memory_order_acq_rel)) {
    }
    host::app::runlog_line(false, "vkx: performance overlay %s (F9)",
                           host::gfx::perf_hud_level_name(PerfHudLevel(g_level.load(std::memory_order_acquire))));
}

namespace {

// The F10 settings menu's panel, centred, or empty while the menu is closed.
std::span<const host::gfx::PerfHudQuad> settings_panel(const host::gfx::VkDeviceContext::PresentHudPicture& picture,
                                                       host::gfx::PerfHudCorner corner, PerfHud*& menu_hud) {
    if (!settings_ui::g_menu_open.load(std::memory_order_acquire)) {
        delete menu_hud;
        menu_hud = nullptr;
        return {};
    }
    if (!menu_hud)
        menu_hud = new PerfHud;
    static std::vector<host::gfx::HudRow> rows;
    static std::vector<std::string> tabs;
    rows.clear();
    int current = 0;
    {
        const auto host_text = g_menu.load(std::memory_order_acquire);
        const bool host_shown = g_menu_visible.load(std::memory_order_acquire) && host_text;
        std::lock_guard<std::mutex> lk(settings_ui::g_menu_mu);
        settings_ui::menu_init_locked();
        settings_ui::follow_overlay_locked();
        tabs = vkx::settings_menu::tabs(settings_ui::g_menu_state);
        current = settings_ui::g_menu_state.page;
        for (auto& l : vkx::settings_menu::view(settings_ui::g_menu_state,
                                                host_shown ? std::string_view(*host_text) : std::string_view{}))
            rows.push_back({std::move(l.label), std::move(l.value), l.style});
    }
    return menu_hud->panel("SETTINGS", rows, picture.width, picture.height, corner, /*centred=*/true, tabs, current);
}

} // namespace

void hud_attach(host::gfx::VkDeviceContext& dev) {
    settings_ui::g_dev = &dev;
    auto overlay = [&dev](const host::gfx::VkDeviceContext::PresentHudPicture& picture) {
        static Feed* feed = nullptr; // the presenting thread's only; a HUD switched off keeps nothing
        static PerfHud* notice_hud = nullptr; // the compile notice's own, so the HUD's layout is kept
        static PerfHud* menu_hud = nullptr;   // the F10 settings menu's own
        static PerfHud* host_notice_hud = nullptr; // the host's line's own (vkx_notice_show)
        static Compiles compiles;
        static std::vector<host::gfx::PerfHudQuad> combined;
        const PerfHudLevel level = PerfHudLevel(g_level.load(std::memory_order_acquire));
        const auto corner = host::gfx::PerfHudCorner(g_corner.load(std::memory_order_acquire));
        const uint64_t now = now_ns();
        compiles.look(now);
        g_compiling.store(compiles.in_flight, std::memory_order_relaxed);
        // The notice's quads (`offset` pixels in from the corner's edge), or empty.
        auto notice = [&](int offset) -> std::span<const host::gfx::PerfHudQuad> {
            if (!g_notice_on.load(std::memory_order_acquire) || !compiles.showing) {
                delete notice_hud;
                notice_hud = nullptr;
                return {};
            }
            if (!notice_hud)
                notice_hud = new PerfHud;
            char line[96];
            std::snprintf(line, sizeof line, "Building shaders: %u in progress, %llu done", compiles.in_flight,
                          (unsigned long long)compiles.done);
            auto q = notice_hud->notice(line, picture.width, picture.height, corner, offset);
            if (!q.empty())
                g_notice_presents.fetch_add(1, std::memory_order_relaxed);
            return q;
        };
        // The host's lines, in the corner across from the overlay's, `host_offset` pixels in from its edge (under the
        // bar at the top), or empty.
        int host_offset = 0;
        auto host_notice = [&]() -> std::span<const host::gfx::PerfHudQuad> {
            std::string line;
            {
                std::lock_guard<std::mutex> lk(g_host_notice_mu);
                if (g_host_notice.showing(now))
                    line = g_host_notice.text;
            }
            if (line.empty()) {
                delete host_notice_hud;
                host_notice_hud = nullptr;
                return {};
            }
            if (!host_notice_hud)
                host_notice_hud = new PerfHud;
            return host_notice_hud->notice(line, picture.width, picture.height, vkx::host_notice_corner(corner),
                                           host_offset);
        };
        // The F9 overlay and notice as `base` (with its atlas), and the host's line, with the F10 menu's panel over
        // them while it is open. Every PerfHud takes the atlas for the picture's height, so one atlas serves all of
        // their quads.
        auto with_menu = [&](std::span<const host::gfx::PerfHudQuad> base, const host::gfx::HudAtlas* atlas) {
            if (const auto line = host_notice(); !line.empty()) {
                if (base.data() != combined.data())
                    combined.assign(base.begin(), base.end());
                combined.insert(combined.end(), line.begin(), line.end());
                base = combined;
                if (!atlas)
                    atlas = &host_notice_hud->atlas();
            }
            const auto menu = settings_panel(picture, corner, menu_hud);
            if (menu.empty())
                return base.empty() ? host::gfx::VkDeviceContext::PresentHud{}
                                    : host::gfx::VkDeviceContext::PresentHud{base, atlas};
            if (base.data() != combined.data())
                combined.assign(base.begin(), base.end());
            combined.insert(combined.end(), menu.begin(), menu.end());
            return host::gfx::VkDeviceContext::PresentHud{combined, &menu_hud->atlas()};
        };
        // A host menu shown outside the settings menu is independent of the F9 level. It temporarily takes the
        // overlay layer, without changing any saved HUD setting. (The cheats are the settings menu's page: the
        // panel above draws their text.)
        if (g_menu_visible.load(std::memory_order_acquire) &&
            !settings_ui::g_menu_open.load(std::memory_order_acquire)) {
            if (auto menu = g_menu.load(std::memory_order_acquire)) {
                static PerfHud host_menu_hud;
                auto q = host_menu_hud.menu(*menu, picture.width, picture.height);
                return host::gfx::VkDeviceContext::PresentHud{q, &host_menu_hud.atlas()};
            }
        }
        if (level == PerfHudLevel::Off) {
            delete feed;
            feed = nullptr;
            const auto q = notice(0);
            return with_menu(q, q.empty() ? nullptr : &notice_hud->atlas());
        }
        if (!feed)
            feed = new Feed;
        Feed& f = *feed;
        // What takes a lock, a driver query or a file read, as often as the HUD's numbers change.
        const bool detail = !f.detail_ns || now - f.detail_ns >= PerfHud::kRefreshNs;
        PerfHudStats stats;
        dev.perf_hud_stats(stats, detail);
        if (detail) {
            f.detail_ns = now;
            f.ledger.look();
            // Programs made ready, and the ones the driver had to compile while the game ran (the store had none).
            const host::gfx::GplStats gpl = host::gfx::active_gpl_stats();
            f.pipelines = uint64_t(gpl.pr_built) + gpl.fs_built + gpl.compute_resident;
            f.pipelines_built = gpl.binary_misses;
            if (!f.ram_ns || now - f.ram_ns >= 1'000'000'000ull) {
                f.ram_ns = now;
                f.ram_bytes = host::os::resident_bytes();
            }
        }
        stats.frame = picture.frame;
        stats.output_w = picture.width;
        stats.output_h = picture.height;
        // The game's own picture where the upscaler does not say and the host scales it to the window.
        if (!stats.render_w && (picture.source_width != picture.width || picture.source_height != picture.height)) {
            stats.render_w = picture.source_width;
            stats.render_h = picture.source_height;
        }
        stats.game_ms = f.ledger.game_ms;
        stats.render_ms = f.ledger.render_ms;
        stats.submit_ms = f.ledger.submit_ms;
        stats.gpu_ms = f.ledger.gpu_ms;
        stats.pacing_ms = f.ledger.pacing_ms;
        stats.ram_used = f.ram_bytes;
        stats.pipelines = f.pipelines;
        stats.pipelines_built = f.pipelines_built;
        // The package reads are the host's (nativ64's storage): what it last pushed (vkx_hud_storage).
        stats.io_bytes = g_io_bytes.load(std::memory_order_acquire);
        stats.cache_limit = g_cache_limit.load(std::memory_order_relaxed);
        stats.cache_used = g_cache_used.load(std::memory_order_relaxed);
        stats.cache_hits = g_cache_hits.load(std::memory_order_relaxed);
        stats.cache_misses = g_cache_misses.load(std::memory_order_relaxed);
        stats.cache_hit_bytes = g_cache_hit_bytes.load(std::memory_order_relaxed);
        stats.compiling = compiles.in_flight;
        f.hud.frame(now, stats);
        const auto quads = f.hud.build(level, picture.width, picture.height, corner,
                                       g_transparency.load(std::memory_order_acquire));
        if (!quads.empty())
            g_drawn.fetch_add(1, std::memory_order_relaxed);
        // The bar crosses the top whatever the corner: the host's lines at the top go under it.
        if (level == PerfHudLevel::Bar)
            host_offset = f.hud.notice_offset(vkx::host_notice_corner(corner), picture.height);
        if (level == PerfHudLevel::Full) // its panel names the compiles
            return with_menu(quads, &f.hud.atlas());
        // The notice clear of what was drawn: past a smaller panel in its corner, under the bar.
        const auto q = notice(f.hud.notice_offset(corner, picture.height));
        if (q.empty())
            return with_menu(quads, &f.hud.atlas());
        combined.assign(quads.begin(), quads.end());
        combined.insert(combined.end(), q.begin(), q.end());
        return with_menu(combined, &f.hud.atlas());
    };
    // The host's picture under all of it.
    dev.set_present_hud([overlay](const host::gfx::VkDeviceContext::PresentHudPicture& picture) {
        auto hud = overlay(picture);
        hud.picture = host_picture(picture.width, picture.height);
        hud.ui = vkx::host_ui(picture.width, picture.height);
        return hud;
    });
}

bool settings_menu_text_wanted() {
    using namespace settings_ui;
    return g_text_wanted.load(std::memory_order_acquire) && g_menu_open.load(std::memory_order_acquire) &&
           g_host_shown.load(std::memory_order_acquire) && g_host_text.load(std::memory_order_acquire);
}

bool settings_menu_text(const char* text) {
    if (!text || !*text || !settings_menu_text_wanted())
        return false;
    if (VkxMenuPageText f = settings_ui::g_host_text.load(std::memory_order_acquire))
        f(text, uint32_t(strnlen(text, 256)));
    return true;
}

int settings_menu_input(int kind, uint32_t sc, bool down, bool repeat) {
    namespace sm = vkx::settings_menu;
    using namespace settings_ui;
    if (kind == 0 && sc == sm::kF10) {
        if (!down || repeat)
            return 1;
        std::lock_guard<std::mutex> lk(g_menu_mu);
        menu_init_locked();
        if (!g_menu_open.load(std::memory_order_acquire)) {
            follow_overlay_locked();
            g_menu_state.opened();
            g_menu_open.store(true, std::memory_order_release);
            host::app::runlog_line(false, "vkx: settings menu opened (F10)");
            if (g_menu_state.on_host_page())
                host_open(true);
            return 2;
        }
        if (g_menu_state.request_close())
            close_menu_locked();
        return 1;
    }
    if (!g_menu_open.load(std::memory_order_acquire))
        return 0;
    if (kind != 0)
        return 1; // the menu holds the mouse while it is open
    if (sc == sm::kF11)
        return 0; // the mouse release is the host's
    if (sc == sm::kF9) {
        if (down && !repeat)
            hud_next_level();
        return 1;
    }
    std::lock_guard<std::mutex> lk(g_menu_mu);
    follow_overlay_locked();
    sm::Menu& m = g_menu_state;
    const sm::Effect e = m.key(sc, down, repeat);
    if (e.left >= 0 && m.pages[size_t(e.left)].host)
        host_open(false);
    if (e.entered >= 0 && m.pages[size_t(e.entered)].host)
        host_open(true);
    if (e.host_key) {
        VkxMenuPageKey key = g_host_key.load(std::memory_order_acquire);
        // The host's page closed itself (Escape on its first level): so does the menu.
        if (key && key(sc, down ? 1 : 0) == 0 && down) {
            if (m.request_close())
                close_menu_locked(/*tell_host=*/false);
            else
                host_open(true); // the warning first: the host's page stays
        }
        return 1;
    }
    if (e.apply_page >= 0)
        apply_live_locked(m.pages[size_t(e.apply_page)].rows[size_t(e.apply_row)]);
    if (e.save) {
        std::string why;
        m.status = save_locked(why) ? "Applied" : why;
    }
    if (e.close)
        close_menu_locked();
    return e.consumed ? 1 : 0;
}

} // namespace vkx

extern "C" int32_t vkx_hud(int32_t set_level, VkxHudState* out) {
    if (set_level >= VKX_HUD_OFF && set_level <= VKX_HUD_BAR)
        g_level.store(uint8_t(set_level), std::memory_order_release);
    if (!out)
        return 0;
    if (out->struct_size < sizeof(VkxHudState))
        return -1;
    out->level = g_level.load(std::memory_order_acquire);
    out->corner = g_corner.load(std::memory_order_acquire);
    out->presents_drawn = g_drawn.load(std::memory_order_relaxed);
    out->notice_presents = g_notice_presents.load(std::memory_order_relaxed);
    out->compile_notice = g_notice_on.load(std::memory_order_acquire) ? 1 : 0;
    out->compiling = g_compiling.load(std::memory_order_relaxed);
    return 0;
}

// Tests (not in vkx.h, as vkx_window_test_push): presents `frames` pictures of a black width x height image of vkx's
// own through the title's present path, so the HUD feed runs as at a title's presents. The number of presents that
// completed, or -1 before vkx_start, -2 when the image could not be made.
extern "C" int32_t vkx_hud_test_present(uint32_t frames, uint32_t width, uint32_t height) {
    auto* dev = host::gfx::started() ? host::gfx::active_device() : nullptr;
    if (!dev)
        return -1;
    host::gfx::D3D12ResourceDesc desc{};
    desc.dimension = 3; // TEXTURE2D
    desc.width = width;
    desc.height = height;
    desc.depth_or_array_size = 1;
    desc.mip_levels = 1;
    desc.format = 28; // DXGI_FORMAT_R8G8B8A8_UNORM
    desc.sample_desc = {1, 0};
    desc.flags = 0x1; // ALLOW_RENDER_TARGET
    std::string why;
    host::gfx::Image* img = dev->create_image(desc, why);
    if (!img)
        return -2;
    int32_t done = 0;
    for (uint32_t i = 0; i < frames; ++i) {
        host::gfx::PresentRequest req;
        req.source = img;
        req.src_rect = host::gfx::D3D12Rect{0, 0, int32_t(width), int32_t(height)};
        bool shown = false;
        if (dev->present(req, &shown) == 0)
            ++done;
    }
    img->release();
    return done;
}

// Tests (not in vkx.h): marks the window hidden (1) or shown (0) as SDL's minimized/hidden/occluded events do, so the
// next presents take the hidden-window path (images released, not presented; gpu.present_skipped). 0, or -1 before
// vkx_start.
extern "C" int32_t vkx_window_test_hidden(int32_t hidden) {
    auto* dev = host::gfx::started() ? host::gfx::active_device() : nullptr;
    if (!dev)
        return -1;
    dev->set_window_hidden_for_test(hidden != 0);
    return 0;
}
