// The sentence a player reads when the driver lacks an extension vkx needs (driver_advice.h; issue 35: an RTX 3060
// on a driver without VK_EXT_descriptor_heap saw only "the Vulkan device did not start").
#include "gfx/driver_advice.h"

#include <cstdio>
#include <string>

using host::gfx::missing_extension_advice;

static int fails = 0;
static void expect(bool ok, const char* what, const std::string& got) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) {
        std::printf("  got: %s\n", got.c_str());
        ++fails;
    }
}

int main() {
    const std::string nv = missing_extension_advice("VK_EXT_descriptor_heap", 0x10de, "NVIDIA 580.95.05");
    expect(nv == "vkx: the graphics driver cannot run vkx: NVIDIA 580.95.05 does not have VK_EXT_descriptor_heap, "
                 "which vkx needs. NVIDIA drivers from the 595 series have it (595.45.04 and 620 are known to work).",
           "NVIDIA: the driver and the series that has it", nv);
    const std::string amd = missing_extension_advice("VK_EXT_descriptor_heap", 0x1002, "radv Mesa 25.3.1");
    expect(amd.find("Mesa RADV 26.2 or newer has it.") != std::string::npos, "Radeon: the Mesa version", amd);
    const std::string other = missing_extension_advice("VK_EXT_mesh_shader", 0x10de, "");
    expect(other == "vkx: the graphics driver cannot run vkx: this driver does not have VK_EXT_mesh_shader, which "
                    "vkx needs.",
           "another extension, driver unknown", other);
    expect(nv.find('\n') == std::string::npos, "one line", nv);
    std::printf(fails ? "FAILED\n" : "ALL PASS\n");
    return fails ? 1 : 0;
}
