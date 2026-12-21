// The amdgpu sampler on a real Radeon: a Vulkan device (no window, no queue work), CardMemory set up the way GpuMemory
// sets it up, then device-local allocations in steps, printing after each what the ledger reads (VK_EXT_memory_budget,
// the kernel's fdinfo and sysfs figures) next to this process's fdinfo files as the kernel prints them.
//   vkx_amdgpu_sampler_device_test [--gib N] [--hold S]
// --gib: device-local GiB to allocate, in 512 MiB steps (default 2); --hold: seconds to wait at the peak (pid printed),
// so /proc/<pid>/fdinfo/<fd> can be read from outside. Exits 0 with no Radeon (prints SKIP).
#include "gfx/memory/amdgpu_sampler.h"
#include "gfx/memory/card_memory.h"

#include <vulkan/vulkan.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace host::gfx::memory;

namespace {

constexpr uint64_t MiB = 1ull << 20;

double mib(uint64_t b) {
    return double(b) / double(MiB);
}

#define VK(x)                                                                                                          \
    do {                                                                                                               \
        const VkResult r_ = (x);                                                                                       \
        if (r_ != VK_SUCCESS) {                                                                                        \
            std::fprintf(stderr, "FAIL %s = %d\n", #x, int(r_));                                                       \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

void print_ledger(const char* when, const CardMemory& card) {
    const CardMemory::Ledger l = card.ledger();
    std::printf("%s: vkx_card_mib=%.1f budget_ext usage_mib=%.1f budget_mib=%.1f | sysfs vram %.1f/%.1f MiB gtt "
                "%.1f/%.1f MiB | fdinfo clients=%u total_vram_mib=%.1f resident_vram_mib=%.1f evicted_mib=%.1f (%s) | "
                "paged_out_mib=%.1f not_resident_mib=%.1f gtt_short_mib=%.1f steer=%d\n",
                when, mib(l.card_bytes), mib(l.heap.usage), mib(l.heap.raw_budget()), mib(l.amd.vram_used),
                mib(l.amd.vram_total), mib(l.amd.gtt_used), mib(l.amd.gtt_total), l.amd.clients,
                mib(l.amd.proc_total_vram), mib(l.amd.proc_resident_vram), mib(l.amd.evicted),
                amdgpu::evicted_from_name(l.amd.evicted_from), mib(l.paged_out()), mib(l.not_resident()),
                mib(amdgpu::gtt_deficit(l.amd)), l.amd_steer ? 1 : 0);
}

void print_fdinfo(const amdgpu::Sampler& s) {
    for (int fd : s.kept_fds()) {
        std::ifstream f("/proc/self/fdinfo/" + std::to_string(fd));
        std::stringstream ss;
        ss << f.rdbuf();
        std::string out;
        std::istringstream lines(ss.str());
        for (std::string line; std::getline(lines, line);)
            if (line.rfind("drm-client-id", 0) == 0 || line.rfind("drm-pdev", 0) == 0 ||
                line.rfind("drm-total-vram", 0) == 0 || line.rfind("drm-resident-vram", 0) == 0 ||
                line.rfind("drm-resident-gtt", 0) == 0 || line.rfind("amd-evicted-vram", 0) == 0)
                out += "  " + line + "\n";
        std::printf("  /proc/self/fdinfo/%d:\n%s", fd, out.c_str());
    }
}

} // namespace

int main(int argc, char** argv) {
    uint64_t gib = 2;
    unsigned hold_s = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--gib"))
            gib = std::strtoull(argv[i + 1], nullptr, 10);
        else if (!std::strcmp(argv[i], "--hold"))
            hold_s = unsigned(std::strtoul(argv[i + 1], nullptr, 10));
    }
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst;
    VK(vkCreateInstance(&ici, nullptr, &inst));
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, nullptr);
    std::vector<VkPhysicalDevice> gpus(n);
    vkEnumeratePhysicalDevices(inst, &n, gpus.data());
    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{};
    for (VkPhysicalDevice g : gpus) {
        vkGetPhysicalDeviceProperties(g, &props);
        if (props.vendorID == 0x1002 && props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            gpu = g;
            break;
        }
    }
    if (!gpu) {
        std::printf("SKIP no discrete Radeon\n");
        return 0;
    }
    std::printf("device: %s, pid %d\n", props.deviceName, int(getpid()));
    float prio = 1.0f;
    VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    q.queueCount = 1;
    q.pQueuePriorities = &prio;
    const char* exts[] = {VK_EXT_MEMORY_BUDGET_EXTENSION_NAME};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &q;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = exts;
    VkDevice dev;
    VK(vkCreateDevice(gpu, &dci, nullptr, &dev));

    std::vector<VkDeviceMemory> mems;
    {
        CardMemory card;
        card.init(gpu, dev, /*priority=*/false, /*budget=*/true);
        if (!card.has_amdgpu_sampler()) {
            std::printf("FAIL no amdgpu sampler on a Radeon\n");
            return 1;
        }
        const amdgpu::Sampler& s = *card.amdgpu_sampler();
        std::printf("card dir %s\n", s.device_dir().c_str());
        print_ledger("idle", card);
        print_fdinfo(s);
        uint32_t type = UINT32_MAX;
        const VkPhysicalDeviceMemoryProperties& mp = card.properties();
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            if (mp.memoryTypes[i].heapIndex == card.device_heap_index() &&
                mp.memoryTypes[i].propertyFlags == VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
                type = i;
                break;
            }
        if (type == UINT32_MAX) {
            std::printf("FAIL no plain device-local type\n");
            return 1;
        }
        const uint64_t steps = gib * 2;
        for (uint64_t i = 0; i < steps; ++i) {
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            ai.allocationSize = 512 * MiB;
            ai.memoryTypeIndex = type;
            VkDeviceMemory m;
            VK(card.allocate(MemClass::Target, ai, &m));
            mems.push_back(m);
            // Past the sampler's 250 ms and the budget cache's 100 ms, so each line is a fresh read.
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            char when[32];
            std::snprintf(when, sizeof when, "+%llu MiB", static_cast<unsigned long long>((i + 1) * 512));
            print_ledger(when, card);
        }
        print_fdinfo(s);
        std::printf("sampler: %llu samples, %llu full fdinfo scans, kept fds:",
                    static_cast<unsigned long long>(s.reads()), static_cast<unsigned long long>(s.full_scans()));
        for (int fd : s.kept_fds())
            std::printf(" %d", fd);
        std::printf("\n");
        if (hold_s) {
            std::printf("holding %u s (pid %d)\n", hold_s, int(getpid()));
            std::fflush(stdout);
            for (unsigned i = 0; i < hold_s * 4; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(250));
                if (i % 8 == 7)
                    print_ledger("hold", card);
                std::fflush(stdout);
            }
        }
        for (VkDeviceMemory m : mems)
            card.free(m);
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        print_ledger("freed", card);
    }
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);
    std::printf("amdgpu_sampler_device_test: ok\n");
    return 0;
}
