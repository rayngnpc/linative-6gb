#include <cstdio>

#include "gfx/vk_config.h"
#include "os/env.h"

int main() {
    using host::gfx::HdrMode;
    using host::gfx::prefer_wayland_for_hdr;

    int failures = 0;
    auto check = [&](bool ok, const char* what) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", what);
            ++failures;
        }
    };

    if (!host::os::set_env("WAYLAND_DISPLAY", "wayland-0"))
        return 1;
    check(prefer_wayland_for_hdr(HdrMode::On), "On prefers Wayland");
    check(!prefer_wayland_for_hdr(HdrMode::Auto), "Auto leaves the choice to SDL");
    check(!prefer_wayland_for_hdr(HdrMode::Off), "Off leaves the choice to SDL");
    check(host::os::set_env("WAYLAND_DISPLAY", "") && !prefer_wayland_for_hdr(HdrMode::On),
          "On ignores an empty WAYLAND_DISPLAY");
    check(host::os::unset_env("WAYLAND_DISPLAY") && !prefer_wayland_for_hdr(HdrMode::On),
          "On ignores a missing WAYLAND_DISPLAY");
    if (failures)
        return 1;
    std::puts("hdr_wayland_test: ok");
    return 0;
}
