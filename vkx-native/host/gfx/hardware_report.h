// The hardware report (vkx_hardware_report, ABI 0.49): what the card offers and what vkx would choose on it (memory
// types, the frame arena's layout, queue families and queues, the features vkx checks), from a temporary instance and
// device made by the same rules as the real one (queue_plan.h, memory_type_pick.h, rtx_compat.h). No window.
//
// Text: one `key=value` per line, keys grouped by their first word (card, heap.N, type.N, memory, family.N, queues,
// feature, vkx). The launcher's Hardware page and issue report read it.
#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "gfx/memory/memory_type_pick.h"
#include "gfx/queue_plan.h"

namespace host::gfx {

struct VkBackendConfig;

// One Vulkan device of the system, for the Hardware page's card list.
struct GpuEntry {
    std::string name;
    VkPhysicalDeviceType type = VK_PHYSICAL_DEVICE_TYPE_OTHER;
    std::string pci; // "0000:02:00.0", empty without VK_EXT_pci_bus_info
};

struct HardwareFacts {
    std::vector<GpuEntry> gpus; // every Vulkan device, in enumeration order (the report's gpu.N lines)
    VkPhysicalDeviceProperties props{};
    std::string driver_name, driver_info;
    bool has_pci = false;
    uint32_t pci_domain = 0, pci_bus = 0, pci_device = 0, pci_function = 0;
    VkPhysicalDeviceMemoryProperties mem{};
    bool has_budget = false;
    uint64_t heap_budget[VK_MAX_MEMORY_HEAPS]{};
    std::vector<VkQueueFamilyProperties> families;
    QueuePlan queues{};
    // Memory as GpuMemory::initialize sees it: a plain and an exportable (OPAQUE_FD) buffer's memoryTypeBits.
    uint32_t buffer_types = 0, export_types = 0;
    uint32_t rebar_type = UINT32_MAX; // DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT among buffer_types
    memory::TwinTypes twin{};
    bool unified = false, placed = false, export_fd = false, small_bar_host = false;
    std::string requirements; // GpuMemory::check_discrete_requirements: empty when vkx can run
    // The features vkx checks or uses where present, in report order.
    std::vector<std::pair<const char*, bool>> features;
    uint32_t subgroup_min = 0, subgroup_max = 0;
    bool rtx_compat = false, anr = false;
};

// The report text for these facts (no Vulkan calls: tests feed fake properties).
std::string format_hardware_report(const HardwareFacts& f);

// The frame arena's layout as tier_placement.cpp places it: "rebar", or "sysmem_twin" with its reason
// ("small_bar", "rebar_not_exportable", "no_rebar"); "none" when no exportable host-visible type exists;
// "unified" on a device whose memory is the system's.
struct ArenaLayout {
    const char* mode;
    const char* reason;
    uint32_t type;
};
ArenaLayout arena_layout(const HardwareFacts& f);

// Fills `f` for the card `cfg` picks (device.name, else the first discrete GPU) with its queue settings. false with
// `why` when there is no Vulkan or no such card.
bool collect_hardware_facts(const VkBackendConfig& cfg, HardwareFacts& f, std::string& why);

} // namespace host::gfx
