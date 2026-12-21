// The in-game settings menu's model (F10): pages of rows, what a key does to them, what a save writes and what the
// panel shows. No drawing and no device: vkx_hud.cpp drives it on the window thread under its lock and draws view()
// on the presenting thread; tests/settings_menu_test.cpp covers it on the CPU.
//
// The rows come from the launcher (one source: its switches.toml). At a start it writes the run's menu description,
// NATIV64_INGAME_MENU, as tab-separated lines:
//   page   <id>  <label>
//   row    <key> <label> <value the run started with>
//   choice <value> <label>          (the row above's, in order)
// A page the host draws (the cheats) is added with add_host_page(); its keys go to the host.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace vkx::settings_menu {

// HID usages (SDL scancodes), as vkx's window passes them.
inline constexpr uint32_t kEnter = 40, kEsc = 41, kTab = 43, kF9 = 66, kF10 = 67, kF11 = 68, kPageUp = 75,
                          kPageDown = 78, kRight = 79, kLeft = 80, kDown = 81, kUp = 82, kPadEnter = 88,
                          kLShift = 225, kRShift = 229;

struct Choice {
    std::string value, label;
};

enum class When : uint8_t { NextLaunch, Now };

struct Row {
    std::string key, label;
    std::vector<Choice> choices;
    int at = 0, launched = 0;
    bool touched = false; // changed by a key since then: only these are applied
    When when = When::NextLaunch;
    int base = 0; // the value when the menu opened or was last applied: Esc without applying goes back to it
    const std::string& value() const { return choices[size_t(at)].value; }
};

struct Page {
    std::string id, label;
    std::vector<Row> rows;
    bool host = false; // drawn and driven by the host
    int sel = 0, top = 0;
};

inline std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\r' || s.front() == '\n'))
        s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\r' || s.back() == '\n'))
        s.remove_suffix(1);
    return s;
}

inline bool number(std::string_view s, double& out) {
    if (s.empty())
        return false;
    std::string t(s);
    char* end = nullptr;
    out = std::strtod(t.c_str(), &end);
    return end && *end == 0;
}

// The choice whose value is `v` (or the same number), or -1.
inline int find(const Row& r, std::string_view v) {
    v = trim(v);
    for (size_t i = 0; i < r.choices.size(); ++i)
        if (r.choices[i].value == v)
            return int(i);
    double n = 0;
    if (number(v, n))
        for (size_t i = 0; i < r.choices.size(); ++i) {
            double c = 0;
            if (number(r.choices[i].value, c) && std::fabs(c - n) < 1e-4)
                return int(i);
        }
    return -1;
}

// The row starts at `v`: one of its choices, or a typed value added as a choice of its own.
inline void start_at(Row& r, std::string_view v) {
    int i = find(r, v);
    if (i < 0) {
        const std::string t(trim(v));
        r.choices.push_back({t, t});
        i = int(r.choices.size()) - 1;
    }
    r.at = r.launched = i;
}

inline std::vector<std::string_view> fields(std::string_view line) {
    std::vector<std::string_view> f;
    size_t at = 0;
    for (;;) {
        const size_t tab = line.find('\t', at);
        f.push_back(line.substr(at, tab == std::string_view::npos ? std::string_view::npos : tab - at));
        if (tab == std::string_view::npos)
            return f;
        at = tab + 1;
    }
}

// The launcher's description into pages. False (and why) when it has no usable row.
inline bool parse(std::string_view text, std::vector<Page>& pages, std::string& why) {
    pages.clear();
    Row* row = nullptr;
    std::string current;
    auto finish = [&] {
        if (!row)
            return;
        if (row->choices.empty() && current.empty())
            pages.back().rows.pop_back();
        else
            start_at(*row, current);
        row = nullptr;
    };
    size_t at = 0;
    int line_no = 0;
    while (at <= text.size()) {
        const size_t nl = text.find('\n', at);
        std::string_view line = text.substr(at, nl == std::string_view::npos ? std::string_view::npos : nl - at);
        at = nl == std::string_view::npos ? text.size() + 1 : nl + 1;
        ++line_no;
        if (!line.empty() && line.back() == '\r')
            line.remove_suffix(1);
        if (line.empty() || line[0] == '#')
            continue;
        const auto f = fields(line);
        if (f[0] == "page" && f.size() >= 3) {
            finish();
            pages.push_back({std::string(f[1]), std::string(f[2]), {}, false, 0, 0});
        } else if (f[0] == "row" && f.size() >= 4 && !pages.empty()) {
            finish();
            pages.back().rows.push_back({std::string(f[1]), std::string(f[2]), {}, 0, 0, false, When::NextLaunch});
            row = &pages.back().rows.back();
            current = std::string(f[3]);
        } else if (f[0] == "choice" && f.size() >= 3 && row) {
            row->choices.push_back({std::string(f[1]), std::string(f[2])});
        } else {
            why = "line " + std::to_string(line_no) + " of the menu description is not understood";
            pages.clear();
            return false;
        }
    }
    finish();
    std::vector<Page> kept;
    for (Page& p : pages)
        if (!p.rows.empty())
            kept.push_back(std::move(p));
    pages = std::move(kept);
    if (pages.empty()) {
        why = "the menu description has no rows";
        return false;
    }
    return true;
}

// The row that runs the frame generator a run started with: frame interpolation's when it names a generator,
// else DLSS frame generation's when it is on, else none. Only that row may pause or resume generation live.
inline const char* generator_row(const char* motion_fg, const char* dlss_fg) {
    auto on = [](const char* v) {
        const std::string_view s = v ? trim(v) : std::string_view{};
        return !s.empty() && s != "off" && s != "0";
    };
    if (on(motion_fg))
        return "NATIV64_VKX_MOTION_FG";
    if (on(dlss_fg))
        return "NATIV64_VKX_DLSS_FG";
    return nullptr;
}

// Whether the generator row at its value pauses generation (its "off").
inline bool generator_paused(const Row& r) {
    const std::string_view v = r.value();
    return v == "off" || v.empty() || v == "0";
}

// What a key asks of the caller.
struct Effect {
    bool consumed = true;   // false: the key goes on to the game (a release outside the host's page)
    bool close = false;     // close the menu (unapplied changes are discarded: Menu::discard)
    bool save = false;      // apply: write the touched rows
    int apply_page = -1;    // a live row changed: apply it now
    int apply_row = -1;
    bool host_key = false;  // the key belongs to the host's page
    int left = -1, entered = -1; // the page left and the page entered (a page change)
};

struct Menu {
    std::vector<Page> pages;
    int page = 0;
    bool shift = false;
    size_t visible = 14; // rows the panel shows of a page; the rest scroll
    std::string status;
    bool warned = false; // Esc was pressed once with unapplied changes: the next Esc (or F10) closes without them

    static constexpr const char* kUnappliedWarning =
        "Changes not applied will be lost: Enter applies them, Esc again closes without them";

    // The menu opens: every row's value is its starting point for a discard.
    void opened() {
        for (Page& p : pages)
            for (Row& r : p.rows) {
                r.base = r.at;
                r.touched = false;
            }
        status.clear();
        warned = false;
        shift = false;
    }

    // Esc or F10 asks to close. With unapplied changes the first ask only warns; the next one closes.
    bool request_close() {
        if (any_touched() && !warned) {
            warned = true;
            status = kUnappliedWarning;
            return false;
        }
        return true;
    }

    // Closing without applying: every touched row goes back to its base. Returns the live rows that changed back
    // (page, row), so the caller can undo what they did now.
    std::vector<std::pair<int, int>> discard() {
        std::vector<std::pair<int, int>> live;
        for (size_t pi = 0; pi < pages.size(); ++pi)
            for (size_t ri = 0; ri < pages[pi].rows.size(); ++ri) {
                Row& r = pages[pi].rows[ri];
                if (!r.touched)
                    continue;
                const bool moved = r.at != r.base;
                r.at = r.base;
                r.touched = false;
                if (moved && r.when == When::Now)
                    live.emplace_back(int(pi), int(ri));
            }
        warned = false;
        return live;
    }

    bool any_touched() const {
        for (const Page& p : pages)
            for (const Row& r : p.rows)
                if (r.touched)
                    return true;
        return false;
    }
    Row* row(std::string_view key) {
        for (Page& p : pages)
            for (Row& r : p.rows)
                if (r.key == key)
                    return &r;
        return nullptr;
    }
    void add_host_page(std::string label) {
        Page p;
        p.id = "host";
        p.label = std::move(label);
        p.host = true;
        pages.push_back(std::move(p));
    }
    bool on_host_page() const { return !pages.empty() && pages[size_t(page)].host; }

    void keep_visible(Page& p) const {
        const int n = int(p.rows.size()), v = int(visible ? visible : 1);
        if (p.sel < p.top)
            p.top = p.sel;
        if (p.sel >= p.top + v)
            p.top = p.sel - v + 1;
        if (p.top > std::max(0, n - v))
            p.top = std::max(0, n - v);
        if (p.top < 0)
            p.top = 0;
    }

    // A key while the menu is open (F10, which opens and closes it, and F9 are the caller's).
    Effect key(uint32_t usage, bool down, bool repeat) {
        Effect e;
        if (usage == kLShift || usage == kRShift)
            shift = down;
        if (pages.empty())
            return e;
        const bool page_key = usage == kTab || usage == kPageUp || usage == kPageDown;
        if (on_host_page() && !page_key) {
            e.host_key = true;
            return e;
        }
        if (!down) {
            e.consumed = page_key; // releases go on, so no key stays held in the game
            return e;
        }
        if (usage != kEsc && usage != kLShift && usage != kRShift && warned) {
            warned = false; // any other key takes the warning back
            status.clear();
        }
        Page& p = pages[size_t(page)];
        const int n = int(pages.size());
        if (page_key) {
            if (repeat && usage == kTab)
                return e;
            const bool back = usage == kPageUp || (usage == kTab && shift);
            e.left = page;
            page = (page + (back ? n - 1 : 1)) % n;
            e.entered = page;
            status.clear();
            return e;
        }
        if (usage == kEsc) {
            e.close = request_close();
            return e;
        }
        if (usage == kEnter || usage == kPadEnter) {
            e.save = true;
            return e;
        }
        if (p.rows.empty())
            return e;
        const int rows = int(p.rows.size());
        if (usage == kUp) {
            p.sel = (p.sel + rows - 1) % rows;
            keep_visible(p);
        } else if (usage == kDown) {
            p.sel = (p.sel + 1) % rows;
            keep_visible(p);
        } else if (usage == kLeft || usage == kRight) {
            Row& r = p.rows[size_t(p.sel)];
            const int k = int(r.choices.size());
            if (k > 1) {
                r.at = (r.at + (usage == kRight ? 1 : k - 1)) % k;
                r.touched = true;
                if (r.when == When::Now) {
                    e.apply_page = page;
                    e.apply_row = p.sel;
                    status = "Applied now";
                } else {
                    status = r.at == r.launched ? "As launched" : "Takes effect at the next launch";
                }
            }
        }
        return e;
    }

    // ingame.conf after a save: `existing`'s KEY=VALUE lines with every touched row's value put in (rows untouched
    // in this session keep whatever the file had). Comments are replaced by the header.
    std::string merged(std::string_view existing) const {
        std::vector<std::pair<std::string, std::string>> kv;
        size_t at = 0;
        while (at < existing.size()) {
            const size_t nl = existing.find('\n', at);
            std::string_view line =
                existing.substr(at, nl == std::string_view::npos ? std::string_view::npos : nl - at);
            at = nl == std::string_view::npos ? existing.size() : nl + 1;
            line = trim(line);
            const size_t eq = line.find('=');
            if (line.empty() || line[0] == '#' || eq == std::string_view::npos)
                continue;
            kv.emplace_back(std::string(trim(line.substr(0, eq))), std::string(trim(line.substr(eq + 1))));
        }
        for (const Page& p : pages)
            for (const Row& r : p.rows) {
                if (!r.touched)
                    continue;
                bool put = false;
                for (auto& [k, v] : kv)
                    if (k == r.key) {
                        v = r.value();
                        put = true;
                    }
                if (!put)
                    kv.emplace_back(r.key, r.value());
            }
        std::string out = "# Written by the in-game menu (F10); the launcher takes these at its start\n";
        for (const auto& [k, v] : kv)
            out += k + "=" + v + "\n";
        return out;
    }

    // After an apply: what was written is no longer pending, and a later discard goes back to it.
    void saved() {
        for (Page& p : pages)
            for (Row& r : p.rows) {
                r.touched = false;
                r.base = r.at;
            }
        warned = false;
    }
};

// One line of the panel.
struct Line {
    std::string label, value;
    uint8_t style = 0; // as host::gfx::HudRow: 0 a row, 1 selected, 2 a quiet note, 3 a value in the warning colour
};

// The page strip: every page's label, in order. The panel marks the current one (Menu::page).
inline std::vector<std::string> tabs(const Menu& m) {
    std::vector<std::string> out;
    for (const Page& p : m.pages)
        out.push_back(p.label);
    return out;
}

// The host's text (vkx_set_menu_text: newline-separated rows, '>' marks the selected one, its first row the host's
// title) as panel lines.
inline std::vector<Line> host_lines(std::string_view text) {
    std::vector<Line> out;
    size_t at = 0;
    bool first = true;
    while (at < text.size()) {
        const size_t nl = text.find('\n', at);
        std::string_view line = text.substr(at, nl == std::string_view::npos ? std::string_view::npos : nl - at);
        at = nl == std::string_view::npos ? text.size() : nl + 1;
        if (first) {
            first = false;
            continue;
        }
        Line l;
        if (!line.empty() && line[0] == '>') {
            l.style = 1;
            line.remove_prefix(1);
        }
        const size_t gap = line.find("     ");
        if (gap == std::string_view::npos) {
            l.label = std::string(trim(line));
            if (l.style != 1)
                l.style = 2;
        } else {
            l.label = std::string(trim(line.substr(0, gap)));
            l.value = std::string(trim(line.substr(gap)));
        }
        if (l.label.empty() && l.value.empty())
            continue;
        out.push_back(std::move(l));
    }
    return out;
}

// The panel's lines for the menu as it stands; `host_text` is the host page's.
inline std::vector<Line> view(const Menu& m, std::string_view host_text) {
    std::vector<Line> out;
    if (m.pages.empty())
        return out;
    const Page& p = m.pages[size_t(m.page)];
    if (p.host) {
        auto h = host_lines(host_text);
        if (h.empty())
            out.push_back({"Not ready yet: load a story save first", "", 2});
        for (Line& l : h)
            out.push_back(std::move(l));
        out.push_back({"Tab / Shift+Tab: page    F10: close", "", 2});
        return out;
    }
    const size_t v = m.visible ? m.visible : 1;
    const size_t top = size_t(std::max(0, p.top)), end = std::min(p.rows.size(), top + v);
    if (top > 0)
        out.push_back({"^ more", "", 2});
    for (size_t i = top; i < end; ++i) {
        const Row& r = p.rows[i];
        const bool later = r.when == When::NextLaunch && r.at != r.launched;
        std::string value = "<  " + r.choices[size_t(r.at)].label + "  >";
        value += r.when == When::Now ? "   now" : "   next launch";
        out.push_back({r.label, value, uint8_t(int(i) == p.sel ? 1 : later ? 3 : 0)});
    }
    if (end < p.rows.size())
        out.push_back({"v more", "", 2});
    out.push_back({"Up / Down: choose    Left / Right: change    Tab / Shift+Tab: page", "", 2});
    out.push_back({"Enter: apply    Esc or F10: close (without applying)", "", 2});
    if (!m.status.empty())
        out.push_back({m.status, "", uint8_t(m.warned ? 3 : 2)});
    return out;
}

} // namespace vkx::settings_menu
