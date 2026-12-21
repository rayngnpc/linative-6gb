// vk_present_timing.h: the flags a timed present carries. No device: chain() is filled from a configured domain.
#include "gfx/vk_present_timing.h"

#include <cstdio>

using namespace host::gfx;

static int failures = 0;
static void check(const char* name, bool ok) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok)
        ++failures;
}

// The flags of the one timing chain() puts behind its VkPresentId2KHR.
static VkPresentTimingInfoFlagsEXT chained_flags(VkDriverId driver, bool vrr, uint64_t not_before_ns) {
    PresentTiming t;
    t.configure_domain_for_test(VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR, 0, VK_PRESENT_MODE_FIFO_KHR, vrr);
    t.set_nearest_refresh(PresentTiming::snaps_to_nearest_refresh(driver));
    const auto* ids = static_cast<const VkPresentId2KHR*>(t.chain(1, not_before_ns, nullptr));
    const auto* infos = static_cast<const VkPresentTimingsInfoEXT*>(ids->pNext);
    return infos->pTimingInfos[0].flags;
}

int main() {
    constexpr VkPresentTimingInfoFlagsEXT kNearest = VK_PRESENT_TIMING_INFO_PRESENT_AT_NEAREST_REFRESH_CYCLE_BIT_EXT;
    constexpr uint64_t kTarget = 1'000'000'000ull;

    check("radv_no_snap", !PresentTiming::snaps_to_nearest_refresh(VK_DRIVER_ID_MESA_RADV));
    check("anv_no_snap", !PresentTiming::snaps_to_nearest_refresh(VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA));
    check("nvk_no_snap", !PresentTiming::snaps_to_nearest_refresh(VK_DRIVER_ID_MESA_NVK));
    check("nvidia_snaps", PresentTiming::snaps_to_nearest_refresh(VK_DRIVER_ID_NVIDIA_PROPRIETARY));
    check("amd_proprietary_snaps", PresentTiming::snaps_to_nearest_refresh(VK_DRIVER_ID_AMD_PROPRIETARY));

    // Fixed refresh, paced: NVIDIA keeps the snap, Mesa sends 0 (Mesa would take half a refresh off the target).
    check("fixed_nvidia_flag", chained_flags(VK_DRIVER_ID_NVIDIA_PROPRIETARY, false, kTarget) == kNearest);
    check("fixed_radv_no_flag", chained_flags(VK_DRIVER_ID_MESA_RADV, false, kTarget) == 0);
    check("fixed_anv_no_flag", chained_flags(VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA, false, kTarget) == 0);
    // VRR and unpaced presents never carry it, on either driver.
    check("vrr_nvidia_no_flag", chained_flags(VK_DRIVER_ID_NVIDIA_PROPRIETARY, true, kTarget) == 0);
    check("vrr_radv_no_flag", chained_flags(VK_DRIVER_ID_MESA_RADV, true, kTarget) == 0);
    check("unpaced_nvidia_no_flag", chained_flags(VK_DRIVER_ID_NVIDIA_PROPRIETARY, false, 0) == 0);

    check("target_flags_table", PresentTiming::target_flags(true, false, true) == kNearest &&
                                    PresentTiming::target_flags(true, false, false) == 0 &&
                                    PresentTiming::target_flags(true, true, true) == 0 &&
                                    PresentTiming::target_flags(false, false, true) == 0);
    return failures ? 1 : 0;
}
