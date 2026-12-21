// Device-only benchmark for host/gfx/memory/rebar_prefault.h: first copies into a fresh 64 MiB DEVICE_LOCAL |
// HOST_VISIBLE mapping, with and without prefault_pages() before them. Minor faults from getrusage(RUSAGE_THREAD)
// and wall time, median of the repetitions. Also tries MADV_POPULATE_READ/WRITE on such a mapping and says what the
// kernel answered. Opens no window and records no command buffer.
//
//   ninja vkx_rebar_prefault_bench && ./vkx_rebar_prefault_bench [device-name-substring] [reps]

#include "gfx/memory/rebar_prefault.h"

#include <vulkan/vulkan.h>

#include <sys/mman.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif
#ifndef MADV_POPULATE_WRITE
#define MADV_POPULATE_WRITE 23
#endif

using host::gfx::memory::prefault_pages;
using host::gfx::memory::thread_minor_faults;

namespace {

constexpr uint64_t kBlock = 64ull << 20;

uint64_t now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

struct Dev {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    uint32_t type = UINT32_MAX;
    std::string name;
};

bool open_device(const char* want, Dev& d) {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    if (vkCreateInstance(&ici, nullptr, &d.instance) != VK_SUCCESS)
        return false;
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(d.instance, &n, nullptr);
    std::vector<VkPhysicalDevice> pds(n);
    vkEnumeratePhysicalDevices(d.instance, &n, pds.data());
    for (VkPhysicalDevice pd : pds) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(pd, &p);
        if (p.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU || (want && !std::strstr(p.deviceName, want)))
            continue;
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(pd, &mp);
        constexpr VkMemoryPropertyFlags kWant = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t t = 0; t < mp.memoryTypeCount; ++t)
            if ((mp.memoryTypes[t].propertyFlags & kWant) == kWant &&
                mp.memoryHeaps[mp.memoryTypes[t].heapIndex].size >= (1ull << 30)) {
                d.type = t;
                break;
            }
        if (d.type == UINT32_MAX)
            continue;
        d.phys = pd;
        d.name = p.deviceName;
        break;
    }
    if (!d.phys)
        return false;
    uint32_t qn = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(d.phys, &qn, nullptr);
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    return vkCreateDevice(d.phys, &dci, nullptr, &d.device) == VK_SUCCESS;
}

struct Mapping {
    VkDeviceMemory mem = VK_NULL_HANDLE;
    uint8_t* p = nullptr;
};

Mapping map_block(const Dev& d) {
    Mapping m;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = kBlock;
    ai.memoryTypeIndex = d.type;
    if (vkAllocateMemory(d.device, &ai, nullptr, &m.mem) != VK_SUCCESS) {
        std::fprintf(stderr, "vkAllocateMemory failed\n");
        std::exit(1);
    }
    void* p = nullptr;
    if (vkMapMemory(d.device, m.mem, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS) {
        std::fprintf(stderr, "vkMapMemory failed\n");
        std::exit(1);
    }
    m.p = static_cast<uint8_t*>(p);
    return m;
}

void unmap_block(const Dev& d, Mapping& m) {
    vkUnmapMemory(d.device, m.mem);
    vkFreeMemory(d.device, m.mem, nullptr);
    m = {};
}

struct Scenario {
    const char* name;
    std::function<void(uint8_t* dst, const uint8_t* src)> run;
};

uint64_t median(std::vector<uint64_t> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v[v.size() / 2];
}

} // namespace

int main(int argc, char** argv) {
    const char* want = argc > 1 ? argv[1] : nullptr;
    const int reps = argc > 2 ? std::max(1, std::atoi(argv[2])) : 7;
    Dev d;
    if (!open_device(want, d)) {
        std::fprintf(stderr, "no discrete device%s%s with a >=1 GiB DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT type\n",
                     want ? " matching " : "", want ? want : "");
        return 1;
    }
    std::printf("device: %s  type %u  block %llu MiB  reps %d\n", d.name.c_str(), d.type,
                static_cast<unsigned long long>(kBlock >> 20), reps);

    // MADV_POPULATE_* on a fresh mapping.
    {
        Mapping m = map_block(d);
        for (int adv : {MADV_POPULATE_READ, MADV_POPULATE_WRITE}) {
            const uint64_t f0 = thread_minor_faults();
            errno = 0;
            const int r = madvise(m.p, kBlock, adv);
            const int e = errno;
            std::printf("madvise(%s) = %d errno=%d (%s) faults=%llu\n",
                        adv == MADV_POPULATE_READ ? "MADV_POPULATE_READ" : "MADV_POPULATE_WRITE", r, e,
                        e ? std::strerror(e) : "-", static_cast<unsigned long long>(thread_minor_faults() - f0));
        }
        unmap_block(d, m);
    }

    // Source: ordinary RAM, touched, page-aligned with slack for offset copies.
    auto* src = static_cast<uint8_t*>(std::aligned_alloc(4096, kBlock + (1 << 20)));
    for (uint64_t i = 0; i < kBlock + (1 << 20); ++i)
        src[i] = static_cast<uint8_t>(i * 131u);

    const std::vector<Scenario> scenarios = {
        {"memcpy 64 MiB, src/dst page-aligned", [](uint8_t* dst, const uint8_t* s) { std::memcpy(dst, s, kBlock); }},
        {"memcpy 64 KiB pieces, page-aligned (vkx seed/frame copies)",
         [](uint8_t* dst, const uint8_t* s) {
             for (uint64_t o = 0; o < kBlock; o += 64 << 10)
                 std::memcpy(dst + o, s + o, 64 << 10);
         }},
        {"memcpy 1 MiB pieces, page-aligned",
         [](uint8_t* dst, const uint8_t* s) {
             for (uint64_t o = 0; o < kBlock; o += 1 << 20)
                 std::memcpy(dst + o, s + o, 1 << 20);
         }},
        {"memcpy 256 KiB pieces, dst-src = 64 mod 4096",
         [](uint8_t* dst, const uint8_t* s) {
             for (uint64_t o = 0; o + (256 << 10) + 64 <= kBlock; o += 256 << 10)
                 std::memcpy(dst + o + 64, s + o, 256 << 10);
         }},
        {"memcpy 256 KiB pieces, dst-src = 2048 mod 4096",
         [](uint8_t* dst, const uint8_t* s) {
             for (uint64_t o = 0; o + (256 << 10) + 2048 <= kBlock; o += 256 << 10)
                 std::memcpy(dst + o + 2048, s + o, 256 << 10);
         }},
        {"memset 64 MiB then 64 KiB pieces (copy_frame_data_locked)",
         [](uint8_t* dst, const uint8_t* s) {
             std::memset(dst, 0, kBlock);
             for (uint64_t o = 0; o < kBlock; o += 64 << 10)
                 std::memcpy(dst + o, s + o, 64 << 10);
         }},
        {"memcpy 16 KiB, every 1 MiB (sparse first writes)",
         [](uint8_t* dst, const uint8_t* s) {
             for (uint64_t o = 0; o < kBlock; o += 1 << 20)
                 std::memcpy(dst + o, s + o, 16 << 10);
         }},
    };

    // Three runs per repetition, each on a fresh mapping: no prefault; a read of every 4 KiB page (the plain walk);
    // prefault_pages() (one read per 64 KiB where a probe shows 16-page faults, nothing past the first read where
    // that read took no fault).
    auto walk_4k = [](const uint8_t* p) {
        const uint64_t f0 = thread_minor_faults();
        const uint64_t t0 = now_ns();
        for (uint64_t o = 0; o < kBlock; o += 4096)
            (void)*reinterpret_cast<const volatile uint8_t*>(p + o);
        return std::pair<uint64_t, uint64_t>{thread_minor_faults() - f0, (now_ns() - t0) / 1000};
    };
    std::printf("\nmedian of %d; flt = minor faults on this thread, times in us\n", reps);
    std::printf("%-58s | %6s %6s | %6s %6s %6s %6s | %6s %6s %6s %6s\n", "", "none", "", "4 KiB", "walk", "", "",
                "prefa", "ult_pa", "ges()", "");
    std::printf("%-58s | %6s %6s | %6s %6s %6s %6s | %6s %6s %6s %6s\n", "scenario", "flt", "copy", "pf_flt", "pf_us",
                "flt", "total", "pf_flt", "pf_us", "flt", "total");
    for (const Scenario& sc : scenarios) {
        std::vector<uint64_t> v[10];
        for (int r = 0; r < reps; ++r) {
            for (int mode = 0; mode < 3; ++mode) {
                Mapping m = map_block(d);
                uint64_t pflt = 0, pus = 0;
                if (mode == 1) {
                    std::tie(pflt, pus) = walk_4k(m.p);
                } else if (mode == 2) {
                    const auto res = prefault_pages(m.p, kBlock);
                    pflt = res.faults;
                    pus = res.ns / 1000;
                }
                const uint64_t f0 = thread_minor_faults();
                const uint64_t t0 = now_ns();
                sc.run(m.p, src);
                const uint64_t us = (now_ns() - t0) / 1000;
                const uint64_t flt = thread_minor_faults() - f0;
                if (mode == 0) {
                    v[0].push_back(flt);
                    v[1].push_back(us);
                } else {
                    const int b = mode == 1 ? 2 : 6;
                    v[b].push_back(pflt);
                    v[b + 1].push_back(pus);
                    v[b + 2].push_back(flt);
                    v[b + 3].push_back(pus + us);
                }
                unmap_block(d, m);
            }
        }
        std::printf("%-58s |", sc.name);
        for (int i = 0; i < 10; ++i)
            std::printf(" %6llu%s", static_cast<unsigned long long>(median(v[i])), i == 1 || i == 5 ? " |" : "");
        std::printf("\n");
    }

    // On a mapping already faulted: the 4 KiB walk costs its uncached reads again, prefault_pages() one read.
    {
        Mapping m = map_block(d);
        (void)walk_4k(m.p);
        std::vector<uint64_t> walk_us, pf_us;
        for (int r = 0; r < reps; ++r) {
            walk_us.push_back(walk_4k(m.p).second);
            pf_us.push_back(prefault_pages(m.p, kBlock).ns / 1000);
        }
        std::printf("\nalready-mapped 64 MiB block: 4 KiB walk %llu us, prefault_pages() %llu us\n",
                    static_cast<unsigned long long>(median(walk_us)), static_cast<unsigned long long>(median(pf_us)));
        unmap_block(d, m);
    }
    std::free(src);
    vkDestroyDevice(d.device, nullptr);
    vkDestroyInstance(d.instance, nullptr);
    return 0;
}
