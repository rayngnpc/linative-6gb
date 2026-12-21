// Memory type choice honours the buffer's memoryTypeBits (public issue 30).
#include "gfx/memory/memory_type_pick.h"

#include <cstdio>
#include <cstdlib>

using host::gfx::memory::pick_memory_type;
using host::gfx::memory::pick_twin_types;
using host::gfx::memory::plan_frame_arena;

static int failures = 0;
static void expect(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok)
        ++failures;
}

int main() {
    constexpr VkMemoryPropertyFlags DL = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    constexpr VkMemoryPropertyFlags HV = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    constexpr VkMemoryPropertyFlags HC = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    constexpr VkMemoryPropertyFlags CA = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    VkPhysicalDeviceMemoryProperties p{};
    // 0: DL, 1: HV|HC, 2: HV|HC|CA, 3: DL|HV|HC|CA, 4: DL|HV|HC (images only), 5: DL|HV|HC
    const VkMemoryPropertyFlags types[] = {DL, HV | HC, HV | HC | CA, DL | HV | HC | CA, DL | HV | HC, DL | HV | HC};
    p.memoryTypeCount = 6;
    for (uint32_t i = 0; i < 6; ++i)
        p.memoryTypes[i].propertyFlags = types[i];
    const uint32_t all = 0x3f, buffers = 0x3f & ~(1u << 4);

    expect(pick_memory_type(p, all, DL | HV | HC, 0, CA) == 4, "without the mask the first uncached ReBAR type is 4");
    expect(pick_memory_type(p, buffers, DL | HV | HC, 0, CA) == 5, "a type buffers can't use is skipped (issue 30)");
    expect(pick_memory_type(p, buffers & ~(1u << 5), DL | HV | HC, 0, CA) == 3,
           "the cached ReBAR type when no uncached one is allowed");
    expect(pick_memory_type(p, 1u << 0, DL | HV | HC, 0, CA) == UINT32_MAX, "no ReBAR type allowed: none");
    expect(pick_memory_type(p, buffers, HV | HC | CA, DL) == 2, "cached system memory skips device-local types");
    expect(pick_memory_type(p, buffers & ~(1u << 2), HV | HC | CA, DL) == UINT32_MAX,
           "no cached system type allowed: none");
    expect(pick_memory_type(p, buffers, HV | HC) == 1, "plain host-visible fallback");
    p.memoryTypeCount = 0;
    expect(pick_memory_type(p, all, DL) == UINT32_MAX, "no types: none");

    // Ampere on NVIDIA (RTX 3060 probe, 620.85): 0 none, 1 DL, 2 DL (images), 3 HV|HC, 4 HV|HC|CA, 5 DL|HV|HC.
    // Plain buffers allow 0x3b. Type 5 is the only ReBAR type.
    VkPhysicalDeviceMemoryProperties a{};
    const VkMemoryPropertyFlags ampere[] = {0, DL, DL, HV | HC, HV | HC | CA, DL | HV | HC};
    a.memoryTypeCount = 6;
    for (uint32_t i = 0; i < 6; ++i)
        a.memoryTypes[i].propertyFlags = ampere[i];
    const uint32_t amp_buffers = 0x3b;
    const uint32_t rebar = pick_memory_type(a, amp_buffers, DL | HV | HC, 0, CA);
    expect(rebar == 5, "Ampere: ReBAR type 5");

    // 620: exportable buffers allow the same types; the arena stays in ReBAR on type 5.
    auto plan = plan_frame_arena(pick_twin_types(a, amp_buffers, amp_buffers), false);
    expect(!plan.sysmem && plan.type == 5, "620: frame arena in ReBAR, type 5");

    // 595 (issue 30): the exportable buffer does not allow type 5. The arena must not use it.
    const uint32_t export_595 = amp_buffers & ~(1u << 5);
    plan = plan_frame_arena(pick_twin_types(a, amp_buffers, export_595), false);
    expect(plan.type != UINT32_MAX && (export_595 & (1u << plan.type)),
           "595: the frame arena's type is one an exportable buffer allows (issue 30)");
    expect(plan.sysmem && plan.type == 4, "595: frame arena in cached system memory, type 4");

    // Without cached system memory exportable, plain coherent system memory.
    plan = plan_frame_arena(pick_twin_types(a, amp_buffers, export_595 & ~(1u << 4)), false);
    expect(plan.sysmem && plan.type == 3, "595 without type 4: coherent system memory, type 3");

    // Small-BAR hosts keep the arena in system memory even with an exportable ReBAR type.
    plan = plan_frame_arena(pick_twin_types(a, amp_buffers, amp_buffers), true);
    expect(plan.sysmem && plan.type == 4, "small BAR: system memory, type 4");

    // Nothing host-visible exportable: no plan.
    plan = plan_frame_arena(pick_twin_types(a, amp_buffers, 0x3), false);
    expect(plan.type == UINT32_MAX, "nothing host-visible exportable: no type");
    std::printf("%d failures\n", failures);
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
