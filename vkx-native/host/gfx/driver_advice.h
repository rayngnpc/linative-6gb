// The plain sentence vkx prints when the graphics driver lacks an extension it needs to start (Prepare's and a
// run's log, the launcher's "Not started:" line). Players read it: name the driver and what has the extension.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace host::gfx {

// Every such line starts so; the launcher's Prepare page shows the rest (prepare.py, DRIVER_PREFIX).
inline constexpr std::string_view kDriverAdvicePrefix = "vkx: the graphics driver cannot run vkx: ";

// `driver`: "NVIDIA 580.95.05" (VkPhysicalDeviceDriverProperties name and info), empty when unknown.
inline std::string missing_extension_advice(std::string_view ext, uint32_t vendor, std::string_view driver) {
    std::string s(kDriverAdvicePrefix);
    s += driver.empty() ? std::string_view("this driver") : driver;
    s += " does not have ";
    s += ext;
    s += ", which vkx needs.";
    if (ext == "VK_EXT_descriptor_heap") {
        if (vendor == 0x10de)
            s += " NVIDIA drivers from the 595 series have it (595.45.04 and 620 are known to work).";
        else if (vendor == 0x1002)
            s += " Mesa RADV 26.2 or newer has it.";
        else
            s += " A newer driver may have it.";
    }
    return s;
}

} // namespace host::gfx
