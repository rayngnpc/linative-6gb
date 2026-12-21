// HeldAtFocus (abi/held_at_focus.h): keys down when the window gets the keyboard stay away from the game until released.
#include "held_at_focus.h"

#include <cstdio>

static int failed = 0;
static void check(const char* name, bool ok) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    failed += ok ? 0 : 1;
}

int main() {
    constexpr unsigned kAlt = 226, kTab = 43, kW = 26;
    bool keys[512]{};
    vkx::HeldAtFocus f;
    check("nothing_stale_before_focus", f.pass(kAlt, true) && f.pass(kAlt, false));

    keys[kAlt] = true;
    f.focus(true, keys, 512);
    check("held_press_dropped", !f.pass(kAlt, true));
    check("held_repeat_dropped", !f.pass(kAlt, true));
    check("other_keys_pass", f.pass(kW, true) && f.pass(kW, false));
    check("held_release_dropped", !f.pass(kAlt, false));
    check("next_press_passes", f.pass(kAlt, true) && f.pass(kAlt, false) && !f.any());

    keys[kTab] = true;
    f.focus(true, keys, 512);
    f.focus(false, keys, 512);
    check("focus_loss_forgets", !f.any() && f.pass(kTab, true));

    f.focus(true, keys, 4); // a short state array: only what it covers
    check("short_state", !f.any());
    f.focus(true, nullptr, 512);
    check("no_state", !f.any() && f.pass(9999, true));

    std::printf("%s: %d failed\n", failed ? "FAIL" : "PASS", failed);
    return failed ? 1 : 0;
}
