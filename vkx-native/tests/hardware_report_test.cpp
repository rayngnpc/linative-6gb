// The hardware report's text and the queue plan device creation shares with it (no Vulkan device: fake properties).
#include "gfx/hardware_report.h"

#include <cstdio>
#include <cstring>
#include <string>

using namespace host::gfx;

static int failures = 0;
static void expect(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok)
        ++failures;
}
static bool has_line(const std::string& text, const char* line) {
    const std::string want = std::string(line) + "\n";
    return text.compare(0, want.size(), want) == 0 || text.find("\n" + want) != std::string::npos;
}

// An RTX 3060-like card: heap 0 12 GiB VRAM, heap 1 system memory, heap 2 the 12 GiB BAR; type 3 the ReBAR type.
static HardwareFacts rtx3060() {
    constexpr VkMemoryPropertyFlags DL = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    constexpr VkMemoryPropertyFlags HV = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    constexpr VkMemoryPropertyFlags HC = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    constexpr VkMemoryPropertyFlags CA = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    HardwareFacts f;
    f.props.vendorID = 0x10de;
    f.props.deviceID = 0x2504;
    f.props.deviceType = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    f.props.apiVersion = VK_MAKE_API_VERSION(0, 1, 4, 329);
    std::strcpy(f.props.deviceName, "NVIDIA GeForce RTX 3060");
    f.driver_name = "NVIDIA";
    f.driver_info = "620.85.02";
    f.has_pci = true;
    f.pci_bus = 2;
    f.mem.memoryHeapCount = 3;
    f.mem.memoryHeaps[0] = {12ull << 30, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT};
    f.mem.memoryHeaps[1] = {32ull << 30, 0};
    f.mem.memoryHeaps[2] = {12ull << 30, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT};
    f.has_budget = true;
    f.heap_budget[0] = 11ull << 30;
    f.mem.memoryTypeCount = 4;
    f.mem.memoryTypes[0] = {DL, 0};
    f.mem.memoryTypes[1] = {HV | HC, 1};
    f.mem.memoryTypes[2] = {HV | HC | CA, 1};
    f.mem.memoryTypes[3] = {DL | HV | HC, 2};
    f.buffer_types = f.export_types = 0xf;
    f.rebar_type = 3;
    f.twin = memory::pick_twin_types(f.mem, f.buffer_types, f.export_types);
    f.placed = f.export_fd = true;
    f.families = {{VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT | VK_QUEUE_SPARSE_BINDING_BIT, 16,
                   64, {1, 1, 1}},
                  {VK_QUEUE_TRANSFER_BIT | VK_QUEUE_SPARSE_BINDING_BIT, 2, 64, {1, 1, 1}},
                  {VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT | VK_QUEUE_SPARSE_BINDING_BIT, 8, 64, {1, 1, 1}}};
    f.queues = plan_queues(f.families.data(), uint32_t(f.families.size()), 0, 3, false, 5);
    f.features = {{"mesh_shader", true}, {"descriptor_buffer", false}};
    f.subgroup_min = f.subgroup_max = 32;
    f.rtx_compat = f.anr = true;
    return f;
}

int main() {
    {
        HardwareFacts f = rtx3060();
        f.gpus = {{"NVIDIA GeForce RTX 3060", VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, "0000:02:00.0"},
                  {"Intel(R) Graphics (ARL)", VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, ""}};
        const std::string r = format_hardware_report(f);
        // The card list: every device, the integrated one without a PCI address here.
        for (const char* want : {"gpu.0=NVIDIA GeForce RTX 3060\n", "gpu.0.type=discrete\n", "gpu.0.pci=0000:02:00.0\n",
                                 "gpu.1=Intel(R) Graphics (ARL)\n", "gpu.1.type=integrated\n"})
            if (r.find(want) == std::string::npos) {
                std::fprintf(stderr, "missing %s", want);
                return 1;
            }
        if (r.find("gpu.1.pci=") != std::string::npos) {
            std::fprintf(stderr, "gpu.1 has no PCI address\n");
            return 1;
        }
        expect(has_line(r, "card.name=NVIDIA GeForce RTX 3060"), "card name");
        expect(has_line(r, "card.vendor=0x10de") && has_line(r, "card.device=0x2504"), "PCI ids");
        expect(has_line(r, "card.driver=NVIDIA") && has_line(r, "card.driver_version=620.85.02"), "driver");
        expect(has_line(r, "card.vulkan=1.4.329"), "Vulkan version");
        expect(has_line(r, "card.pci=0000:02:00.0"), "PCI bus");
        expect(has_line(r, "card.video_memory_mib=12288"), "video memory: the largest device-local heap");
        expect(has_line(r, "heap.0=size_mib=12288 device_local=1 budget_mib=11264"), "heap with its budget");
        expect(has_line(r, "type.3=heap=2 flags=device_local,host_visible,host_coherent buffers=1"), "memory type");
        expect(has_line(r, "memory.rebar=yes") && has_line(r, "memory.bar_mib=12288"), "ReBAR and its size");
        expect(has_line(r, "memory.full_bar=1"), "a full BAR");
        expect(has_line(r, "memory.frame_arena=rebar") && has_line(r, "memory.frame_arena_type=3"),
               "the frame arena in ReBAR");
        expect(has_line(r, "memory.requirements=ok"), "requirements met");
        expect(has_line(r, "family.0=flags=graphics,compute,transfer,sparse count=16 timestamp_bits=64"),
               "queue family");
        expect(has_line(r, "queues.universal_family=0") && has_line(r, "queues.compute_family=2") &&
                   has_line(r, "queues.transfer_family=none") && has_line(r, "queues.count=3"),
               "one universal queue and two on the compute-only family");
        expect(has_line(r, "feature.mesh_shader=yes") && has_line(r, "feature.descriptor_buffer=no"), "features");
        expect(has_line(r, "feature.subgroup_min=32"), "wave size");
        expect(has_line(r, "vkx.rtx_compat=1") && has_line(r, "vkx.anr=1"), "vkx's card decisions");
    }
    {
        // NVIDIA 595 (issue 30): the exportable buffer may not use the ReBAR type.
        HardwareFacts f = rtx3060();
        f.export_types = 0x7;
        f.twin = memory::pick_twin_types(f.mem, f.buffer_types, f.export_types);
        const std::string r = format_hardware_report(f);
        expect(has_line(r, "memory.frame_arena=sysmem_twin") &&
                   has_line(r, "memory.frame_arena_reason=rebar_not_exportable") &&
                   has_line(r, "memory.frame_arena_type=2"),
               "no exportable ReBAR type: cached system memory");
        expect(has_line(r, "memory.export_types=0x7") && has_line(r, "memory.twin_types=-1,2"), "the masks");
    }
    {
        HardwareFacts f = rtx3060();
        f.small_bar_host = true;
        f.mem.memoryHeaps[2].size = 256ull << 20;
        const std::string r = format_hardware_report(f);
        expect(has_line(r, "memory.frame_arena_reason=small_bar") && has_line(r, "memory.full_bar=0"),
               "a 256 MiB BAR: small-BAR layout");
    }
    {
        HardwareFacts f = rtx3060();
        f.requirements = "discrete GPU 'x' does not expose full Resizable BAR\nsecond line";
        const std::string r = format_hardware_report(f);
        expect(r.find("memory.requirements=discrete GPU 'x' does not expose full Resizable BAR second line\n") !=
                   std::string::npos,
               "a requirement message stays on one line");
    }
    {
        HardwareFacts f = rtx3060();
        f.unified = true;
        f.props.deviceType = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
        const std::string r = format_hardware_report(f);
        expect(has_line(r, "memory.frame_arena=unified") && has_line(r, "memory.frame_arena_type=none"),
               "an integrated GPU: one memory, no ReBAR layout");
    }
    {
        // The queue plan device creation uses (queue_plan.h).
        const VkQueueFamilyProperties nv[] = {
            {VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT, 16, 64, {1, 1, 1}},
            {VK_QUEUE_TRANSFER_BIT, 2, 64, {1, 1, 1}},
            {VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT, 8, 64, {1, 1, 1}}};
        QueuePlan p = plan_queues(nv, 3, 0, 1, false, 5);
        expect(p.queue_count == 1 && p.compute_family == UINT32_MAX, "one queue: no compute family");
        p = plan_queues(nv, 3, 0, 9, true, 5);
        expect(p.queue_count == 5 && p.compute_family == 2 && p.transfer_family == 1,
               "the cap and an opt-in transfer family");
        const VkQueueFamilyProperties llvmpipe[] = {
            {VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT, 2, 64, {1, 1, 1}}};
        p = plan_queues(llvmpipe, 1, 0, 3, false, 5);
        expect(p.queue_count == 1, "one universal family of two: one queue stays for presenting");
        const VkQueueFamilyProperties other_ts[] = {
            {VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT, 1, 64, {1, 1, 1}}, {VK_QUEUE_COMPUTE_BIT, 4, 36, {1, 1, 1}}};
        p = plan_queues(other_ts, 2, 0, 3, false, 5);
        expect(p.compute_family == UINT32_MAX && p.queue_count == 1,
               "a compute family with other timestamp bits is not used");
        VkPhysicalDeviceProperties props{};
        std::strcpy(props.deviceName, "NVIDIA GeForce RTX 3060");
        props.deviceType = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
        expect(device_wanted(props, "") && device_wanted(props, "RTX 3060") && !device_wanted(props, "RTX 5090"),
               "device pick by name part, else the discrete GPU");
        props.deviceType = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
        expect(!device_wanted(props, ""), "an integrated GPU is not picked without a name");
    }
    std::printf("%s\n", failures ? "FAILED" : "ALL PASS");
    return failures ? 1 : 0;
}
