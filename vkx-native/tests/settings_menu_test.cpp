// The F10 settings menu's model (abi/settings_menu.h): the launcher's description, pages, scrolling, the frame
// generator's live row, the host's page and what a save writes. No window, no device.
#include "settings_menu.h"

#include <cstdio>
#include <string>

namespace sm = vkx::settings_menu;

static int failed = 0;
static void check(const char* name, bool ok) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    failed += ok ? 0 : 1;
}

static const char* kDescription =
    "# nativ64 in-game menu\n"
    "page\tupscaling\tUpscaling\n"
    "row\tNATIV64_VKX_UPSCALER\tUpscaler\tdlss\n"
    "choice\toff\tOff\n"
    "choice\tdlss\tDLSS\n"
    "choice\tfsr4\tFSR 4\n"
    "row\tNATIV64_VKX_UPSCALER_SCALE\tUpscaler render scale\t0.7\n"
    "choice\t\tDefault\n"
    "choice\t1\tNative (1)\n"
    "choice\t0.6666667\tQuality (2/3)\n"
    "page\tframegen\tFrame generation\n"
    "row\tNATIV64_VKX_MOTION_FG\tFrame interpolation\tanr\n"
    "choice\toff\tOff\n"
    "choice\tanr\tANR FG 2x (beta)\n"
    "choice\txefg\tIntel XeFG 2x\n"
    "row\tNATIV64_VKX_DLSS_FG\tDLSS frame generation\toff\n"
    "choice\toff\tOff\n"
    "choice\t2x\t2x\n"
    "choice\t3x\t3x\n"
    "page\tempty\tNothing here\n";

static sm::Menu menu_from(const char* text) {
    sm::Menu m;
    std::string why;
    sm::parse(text, m.pages, why);
    return m;
}

static void press(sm::Menu& m, uint32_t usage) {
    m.key(usage, true, false);
    m.key(usage, false, false);
}

int main() {
    {
        sm::Menu m;
        std::string why;
        check("parse_ok", sm::parse(kDescription, m.pages, why));
        check("empty_page_dropped", m.pages.size() == 2);
        check("start_value", m.pages[0].rows[0].value() == "dlss" && m.pages[0].rows[0].launched == 1);
        const sm::Row& scale = m.pages[0].rows[1];
        check("typed_value_kept", scale.value() == "0.7" && scale.choices.size() == 4);
        sm::Row r{"K", "k", {{"1", "a"}, {"0.6666667", "b"}}};
        check("same_number", sm::find(r, "0.66666670") == 1 && sm::find(r, "2") == -1);
        sm::Menu bad;
        check("garbage_refused", !sm::parse("hello\tworld\n", bad.pages, why) && bad.pages.empty());
        check("no_rows_refused", !sm::parse("page\ta\tA\n", bad.pages, why));
    }
    {
        sm::Menu m = menu_from(kDescription);
        auto e = m.key(sm::kTab, true, false);
        check("tab_next_page", m.page == 1 && e.left == 0 && e.entered == 1);
        m.key(sm::kLShift, true, false);
        m.key(sm::kTab, true, false);
        check("shift_tab_back", m.page == 0);
        m.key(sm::kLShift, false, false);
        m.key(sm::kPageUp, true, false);
        check("page_up_wraps", m.page == 1);
        m.key(sm::kPageDown, true, false);
        check("page_down", m.page == 0);
        check("release_goes_on", !m.key(sm::kUp, false, false).consumed);
        check("esc_closes", m.key(sm::kEsc, true, false).close);
        check("enter_saves", m.key(sm::kEnter, true, false).save);
    }
    {
        // Scrolling: 30 rows, 14 shown.
        std::string text = "page\tgame\tGame settings\n";
        for (int i = 0; i < 30; ++i)
            text += "row\tK" + std::to_string(i) + "\tRow " + std::to_string(i) + "\t\nchoice\t\tDefault\nchoice\tlow\tLow\n";
        sm::Menu m = menu_from(text.c_str());
        check("thirty_rows", m.pages.size() == 1 && m.pages[0].rows.size() == 30);
        for (int i = 0; i < 20; ++i)
            press(m, sm::kDown);
        const sm::Page& p = m.pages[0];
        check("selected_visible", p.sel == 20 && p.top <= 20 && 20 < p.top + int(m.visible));
        auto lines = sm::view(m, "");
        bool above = false, below = false, selected = false;
        for (auto& l : lines) {
            above |= l.label == "^ more";
            below |= l.label == "v more";
            selected |= l.style == 1 && l.label == "Row 20";
        }
        check("more_marks", above && below && selected);
        press(m, sm::kUp);
        for (int i = 0; i < 25; ++i)
            press(m, sm::kUp);
        check("wraps_to_end_visible", m.pages[0].sel == 24 && m.pages[0].top <= 24 && 24 < m.pages[0].top + 14);
    }
    {
        // Run oIiiKs: ANR ran (frame interpolation anr) while DLSS frame generation was off. Cycling DLSS frame
        // generation through its values must never pause ANR; only the frame interpolation row may.
        sm::Menu m = menu_from(kDescription);
        const char* owner = sm::generator_row("anr", "off");
        check("anr_owns_generation", owner && std::string(owner) == "NATIV64_VKX_MOTION_FG");
        check("dlss_fg_owns_without_motion", std::string(sm::generator_row("off", "3x")) == "NATIV64_VKX_DLSS_FG");
        check("no_generator", sm::generator_row(nullptr, "off") == nullptr && sm::generator_row("", nullptr) == nullptr);
        m.row(owner)->when = sm::When::Now;
        m.page = 1;
        m.pages[1].sel = 1; // DLSS frame generation
        bool applied = false;
        for (int i = 0; i < 3; ++i) {
            const auto e = m.key(sm::kRight, true, false);
            applied |= e.apply_row >= 0;
        }
        check("dlss_fg_row_never_live", !applied && m.row("NATIV64_VKX_DLSS_FG")->value() == "off");
        m.pages[1].sel = 0; // frame interpolation
        const auto e = m.key(sm::kLeft, true, false);
        check("interpolation_off_applies", e.apply_page == 1 && e.apply_row == 0);
        check("interpolation_off_pauses", sm::generator_paused(*m.row(owner)));
        m.key(sm::kRight, true, false);
        check("interpolation_back_resumes", !sm::generator_paused(*m.row(owner)));
    }
    {
        // The host's page: only when added, last, and its keys go to the host but for the menu's page keys.
        sm::Menu m = menu_from(kDescription);
        bool host = false;
        for (auto& p : m.pages)
            host |= p.host;
        check("no_cheats_page_by_default", !host);
        m.add_host_page("Cheats");
        check("cheats_page_last", m.pages.back().host && m.pages.back().label == "Cheats");
        m.key(sm::kPageUp, true, false);
        check("on_cheats_page", m.on_host_page());
        const auto up = m.key(sm::kUp, true, false);
        const auto esc = m.key(sm::kEsc, true, false);
        const auto rel = m.key(sm::kEnter, false, false);
        check("host_gets_keys", up.host_key && esc.host_key && !esc.close && rel.host_key);
        const auto tab = m.key(sm::kTab, true, false);
        check("tab_leaves_host_page", !tab.host_key && tab.left == 2 && tab.entered == 0);
        auto lines = sm::view(m, "");
        m.page = 2;
        lines = sm::view(m, "Single-player cheats\n>Money     +1,000,000\nGod mode     Off\nRuns once per press.");
        check("host_lines", lines.size() == 4 && lines[0].style == 1 && lines[0].label == "Money" &&
                                lines[0].value == "+1,000,000" && lines[2].style == 2);
        const auto strip = sm::tabs(m);
        check("tabs_are_the_page_labels", strip.size() == m.pages.size() && strip[0] == m.pages[0].label &&
                                              strip.back() == "Cheats");
    }
    {
        // A save writes the rows changed in this session, into what the file had.
        sm::Menu m = menu_from(kDescription);
        const std::string existing = "# old\nNATIV64_VKX_UPSCALER=fsr4\nNATIV64_VKX_DLSS_FG=2x\nNATIV64_VKX_HUD=full\n";
        check("nothing_touched", !m.any_touched() && m.merged(existing).find("NATIV64_VKX_UPSCALER=fsr4") != std::string::npos);
        m.page = 1;
        m.pages[1].sel = 0;
        m.key(sm::kRight, true, false); // frame interpolation anr -> xefg
        const std::string out = m.merged(existing);
        check("touched_written", out.find("NATIV64_VKX_MOTION_FG=xefg\n") != std::string::npos);
        check("untouched_kept", out.find("NATIV64_VKX_UPSCALER=fsr4\n") != std::string::npos &&
                                    out.find("NATIV64_VKX_DLSS_FG=2x\n") != std::string::npos &&
                                    out.find("NATIV64_VKX_HUD=full\n") != std::string::npos);
        check("untouched_not_written", out.find("NATIV64_VKX_UPSCALER_SCALE") == std::string::npos);
        check("header", out.rfind("# Written by the in-game menu (F10)", 0) == 0 && out.find("# old") == std::string::npos);
        m.saved();
        check("saved_clears", !m.any_touched());
    }
    {
        // Esc without applying: the first press warns, the next one closes; the touched rows go back.
        sm::Menu m = menu_from(kDescription);
        m.opened();
        press(m, sm::kRight); // Upscaler dlss -> fsr4
        check("changed", m.pages[0].rows[0].value() == "fsr4" && m.any_touched());
        const sm::Effect first = m.key(sm::kEsc, true, false);
        check("esc_warns_first", !first.close && m.warned && m.status == sm::Menu::kUnappliedWarning);
        check("warning_drawn", sm::view(m, "").back().style == 3);
        check("esc_again_closes", m.key(sm::kEsc, true, false).close);
        m.discard();
        check("discard_reverts", m.pages[0].rows[0].value() == "dlss" && !m.any_touched() && !m.warned);
        // Another key after the warning takes it back: Esc warns again.
        m.opened();
        press(m, sm::kRight);
        m.key(sm::kEsc, true, false);
        press(m, sm::kDown);
        check("other_key_clears_warning", !m.warned && m.status.empty());
        check("esc_warns_again", !m.key(sm::kEsc, true, false).close);
        // Applied changes are kept: Esc closes at once and a discard keeps them.
        m.opened();
        press(m, sm::kRight);
        check("enter_applies", m.key(sm::kEnter, true, false).save);
        m.saved();
        check("esc_after_apply_closes", m.key(sm::kEsc, true, false).close);
        m.discard();
        check("applied_kept", m.pages[0].rows[0].at == m.pages[0].rows[0].base && !m.any_touched());
        // A live row changed and discarded is reported, so the caller undoes it.
        m.opened();
        m.page = 1;
        press(m, sm::kRight); // Frame interpolation anr -> xefg
        auto live = m.discard();
        check("live_discard_reported", live.size() == (m.pages[1].rows[0].when == sm::When::Now ? 1u : 0u) &&
                                           m.pages[1].rows[0].value() == "anr");
        // Untouched rows close at once.
        m.opened();
        check("no_changes_close_at_once", m.key(sm::kEsc, true, false).close);
    }
    std::printf("%s\n", failed ? "FAILED" : "all passed");
    return failed ? 1 : 0;
}
