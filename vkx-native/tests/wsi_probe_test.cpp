// wsi_probe.h: when the swapchain probe runs and what counts as a refusal (the probe itself needs a window and a
// driver; it was checked on RADV under a private compositor).
#include "gfx/wsi_probe.h"

#include <cstdio>

using namespace host::gfx;

static int failures = 0;
static void check(const char* name, bool ok) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok)
        ++failures;
}

int main() {
    check("radv_window_probes", wsi_probe_applies(VK_DRIVER_ID_MESA_RADV, true, false));
    check("no_window_no_probe", !wsi_probe_applies(VK_DRIVER_ID_MESA_RADV, false, false));
    check("player_setting_kept", !wsi_probe_applies(VK_DRIVER_ID_MESA_RADV, true, true));
    check("nvidia_never", !wsi_probe_applies(VK_DRIVER_ID_NVIDIA_PROPRIETARY, true, false));
    check("other_mesa_never", !wsi_probe_applies(VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA, true, false));
    check("success_not_refused", !wsi_probe_refused(VK_SUCCESS));
    check("host_memory_refused", wsi_probe_refused(VK_ERROR_OUT_OF_HOST_MEMORY));
    check("surface_lost_refused", wsi_probe_refused(VK_ERROR_SURFACE_LOST_KHR));
    check("device_lost_not_refused", !wsi_probe_refused(VK_ERROR_DEVICE_LOST));
    return failures ? 1 : 0;
}
