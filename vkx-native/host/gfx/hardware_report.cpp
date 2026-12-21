#include "gfx/hardware_report.h"

#include <algorithm>
#include <cinttypes>
#include <cstdarg>
#include <cstdio>
#include <cstring>

#include "gfx/memory/card_memory.h"
#include "gfx/memory/gpu_memory.h"
#include "gfx/memory/gpu_memory_internal.h"
#include "gfx/rtx_compat.h"
#include "gfx/vk_backend.h"
#include "gfx/vk_config.h"
#include "gfx/vk_pipeline_types.h"

namespace host::gfx {

namespace {

void line(std::string& out, const char* fmt, ...) __attribute__((format(printf, 2, 3)));
void line(std::string& out, const char* fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    const int n = std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (n > 0)
        out.append(buf, std::min<size_t>(size_t(n), sizeof buf - 1));
    out.push_back('\n');
}

// Values stay on one line: the report is line-based.
std::string one_line(std::string s) {
    std::replace_if(s.begin(), s.end(), [](char c) { return c == '\n' || c == '\r'; }, ' ');
    return s;
}

const char* type_name(VkPhysicalDeviceType t) {
    switch (t) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return "discrete";
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "integrated";
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return "virtual";
    case VK_PHYSICAL_DEVICE_TYPE_CPU: return "cpu";
    default: return "other";
    }
}

std::string memory_flags(VkMemoryPropertyFlags f) {
    std::string s;
    auto add = [&](VkMemoryPropertyFlags bit, const char* name) {
        if (f & bit) {
            if (!s.empty())
                s += ',';
            s += name;
        }
    };
    add(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, "device_local");
    add(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, "host_visible");
    add(VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, "host_coherent");
    add(VK_MEMORY_PROPERTY_HOST_CACHED_BIT, "host_cached");
    add(VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT, "lazily_allocated");
    add(VK_MEMORY_PROPERTY_PROTECTED_BIT, "protected");
    return s.empty() ? "none" : s;
}

std::string queue_flags(VkQueueFlags f) {
    std::string s;
    auto add = [&](VkQueueFlags bit, const char* name) {
        if (f & bit) {
            if (!s.empty())
                s += ',';
            s += name;
        }
    };
    add(VK_QUEUE_GRAPHICS_BIT, "graphics");
    add(VK_QUEUE_COMPUTE_BIT, "compute");
    add(VK_QUEUE_TRANSFER_BIT, "transfer");
    add(VK_QUEUE_SPARSE_BINDING_BIT, "sparse");
    add(VK_QUEUE_VIDEO_DECODE_BIT_KHR, "video_decode");
    add(VK_QUEUE_VIDEO_ENCODE_BIT_KHR, "video_encode");
    add(VK_QUEUE_OPTICAL_FLOW_BIT_NV, "optical_flow");
    return s.empty() ? "none" : s;
}

std::string family_or_none(uint32_t f) {
    return f == UINT32_MAX ? std::string("none") : std::to_string(f);
}

} // namespace

ArenaLayout arena_layout(const HardwareFacts& f) {
    if (f.unified) // integrated GPUs and llvmpipe: one memory, no BAR (GpuMemory's unified path)
        return {"unified", "-", UINT32_MAX};
    const memory::FrameArenaPlan plan = memory::plan_frame_arena(f.twin, f.small_bar_host);
    if (plan.type == UINT32_MAX)
        return {"none", "no_exportable_host_visible_type", UINT32_MAX};
    if (!plan.sysmem)
        return {"rebar", "-", plan.type};
    if (f.small_bar_host)
        return {"sysmem_twin", "small_bar", plan.type};
    return {"sysmem_twin", f.rebar_type == UINT32_MAX ? "no_rebar" : "rebar_not_exportable", plan.type};
}

std::string format_hardware_report(const HardwareFacts& f) {
    std::string out;
    const auto& p = f.props;
    line(out, "card.name=%s", one_line(p.deviceName).c_str());
    line(out, "card.vendor=0x%04x", p.vendorID);
    line(out, "card.device=0x%04x", p.deviceID);
    line(out, "card.type=%s", type_name(p.deviceType));
    line(out, "card.driver=%s", one_line(f.driver_name).c_str());
    line(out, "card.driver_version=%s", one_line(f.driver_info).c_str());
    line(out, "card.vulkan=%u.%u.%u", VK_API_VERSION_MAJOR(p.apiVersion), VK_API_VERSION_MINOR(p.apiVersion),
         VK_API_VERSION_PATCH(p.apiVersion));
    if (f.has_pci)
        line(out, "card.pci=%04x:%02x:%02x.%x", f.pci_domain, f.pci_bus, f.pci_device, f.pci_function);
    uint64_t local = 0;
    for (uint32_t h = 0; h < f.mem.memoryHeapCount && h < VK_MAX_MEMORY_HEAPS; ++h) {
        const auto& heap = f.mem.memoryHeaps[h];
        const bool dl = heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
        if (dl)
            local = std::max<uint64_t>(local, heap.size);
        if (f.has_budget)
            line(out, "heap.%u=size_mib=%" PRIu64 " device_local=%d budget_mib=%" PRIu64, h, heap.size >> 20, dl ? 1 : 0,
                 f.heap_budget[h] >> 20);
        else
            line(out, "heap.%u=size_mib=%" PRIu64 " device_local=%d", h, heap.size >> 20, dl ? 1 : 0);
    }
    line(out, "card.video_memory_mib=%" PRIu64, local >> 20);
    for (uint32_t t = 0; t < f.mem.memoryTypeCount && t < VK_MAX_MEMORY_TYPES; ++t)
        line(out, "type.%u=heap=%u flags=%s buffers=%d", t, f.mem.memoryTypes[t].heapIndex,
             memory_flags(f.mem.memoryTypes[t].propertyFlags).c_str(), (f.buffer_types >> t) & 1u ? 1 : 0);
    const bool rebar = f.rebar_type != UINT32_MAX;
    const uint64_t bar = rebar ? f.mem.memoryHeaps[f.mem.memoryTypes[f.rebar_type].heapIndex].size : 0;
    line(out, "memory.unified=%d", f.unified ? 1 : 0);
    line(out, "memory.rebar=%s", rebar ? "yes" : "no");
    line(out, "memory.rebar_type=%s", family_or_none(f.rebar_type).c_str());
    line(out, "memory.bar_mib=%" PRIu64, bar >> 20);
    line(out, "memory.full_bar=%d", rebar && bar >= std::min<uint64_t>(local, 1ull << 30) ? 1 : 0);
    line(out, "memory.buffer_types=0x%x", f.buffer_types);
    line(out, "memory.export_types=0x%x", f.export_types);
    line(out, "memory.twin_types=%d,%d", f.twin.rebar == UINT32_MAX ? -1 : int(f.twin.rebar),
         f.twin.sysmem == UINT32_MAX ? -1 : int(f.twin.sysmem));
    line(out, "memory.placed=%d", f.placed ? 1 : 0);
    line(out, "memory.external_fd=%d", f.export_fd ? 1 : 0);
    const ArenaLayout arena = arena_layout(f);
    line(out, "memory.frame_arena=%s", arena.mode);
    line(out, "memory.frame_arena_reason=%s", arena.reason);
    line(out, "memory.frame_arena_type=%s", family_or_none(arena.type).c_str());
    line(out, "memory.requirements=%s", f.requirements.empty() ? "ok" : one_line(f.requirements).c_str());
    for (uint32_t q = 0; q < f.families.size(); ++q)
        line(out, "family.%u=flags=%s count=%u timestamp_bits=%u", q, queue_flags(f.families[q].queueFlags).c_str(),
             f.families[q].queueCount, f.families[q].timestampValidBits);
    line(out, "queues.universal_family=%s", family_or_none(f.queues.family).c_str());
    line(out, "queues.compute_family=%s", family_or_none(f.queues.compute_family).c_str());
    line(out, "queues.transfer_family=%s", family_or_none(f.queues.transfer_family).c_str());
    line(out, "queues.count=%u", f.queues.queue_count);
    for (const auto& [name, on] : f.features)
        line(out, "feature.%s=%s", name, on ? "yes" : "no");
    line(out, "feature.subgroup_min=%u", f.subgroup_min);
    line(out, "feature.subgroup_max=%u", f.subgroup_max);
    line(out, "vkx.rtx_compat=%d", f.rtx_compat ? 1 : 0);
    line(out, "vkx.anr=%d", f.anr ? 1 : 0);
    line(out, "vkx.small_bar_host=%d", f.small_bar_host ? 1 : 0);
    for (uint32_t g = 0; g < f.gpus.size(); ++g) {
        line(out, "gpu.%u=%s", g, one_line(f.gpus[g].name).c_str());
        line(out, "gpu.%u.type=%s", g, type_name(f.gpus[g].type));
        if (!f.gpus[g].pci.empty())
            line(out, "gpu.%u.pci=%s", g, f.gpus[g].pci.c_str());
    }
    return out;
}

bool collect_hardware_facts(const VkBackendConfig& cfg, HardwareFacts& f, std::string& why) {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "vkx-host";
    app.apiVersion = VK_API_VERSION_1_4;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE;
    if (const VkResult r = vkCreateInstance(&ici, nullptr, &instance); r != VK_SUCCESS) {
        why = "vkCreateInstance failed (" + std::to_string(int(r)) + ")";
        return false;
    }
    struct InstanceGuard {
        VkInstance i;
        ~InstanceGuard() { vkDestroyInstance(i, nullptr); }
    } instance_guard{instance};

    // The card: the same pick and families as VkDeviceContext::create_instance_and_device (without a surface).
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(instance, &n, nullptr);
    std::vector<VkPhysicalDevice> pds(n);
    vkEnumeratePhysicalDevices(instance, &n, pds.data());
    // Every device for the card list, with its PCI address where the driver gives one.
    for (VkPhysicalDevice cand : pds) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(cand, &p);
        GpuEntry g{p.deviceName, p.deviceType, {}};
        uint32_t ne = 0;
        vkEnumerateDeviceExtensionProperties(cand, nullptr, &ne, nullptr);
        std::vector<VkExtensionProperties> ex(ne);
        vkEnumerateDeviceExtensionProperties(cand, nullptr, &ne, ex.data());
        if (std::any_of(ex.begin(), ex.end(), [](const VkExtensionProperties& x) {
                return std::strcmp(x.extensionName, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME) == 0;
            })) {
            VkPhysicalDevicePCIBusInfoPropertiesEXT pci{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
            VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &pci};
            vkGetPhysicalDeviceProperties2(cand, &p2);
            char addr[32];
            std::snprintf(addr, sizeof addr, "%04x:%02x:%02x.%x", pci.pciDomain, pci.pciBus, pci.pciDevice,
                          pci.pciFunction);
            g.pci = addr;
        }
        f.gpus.push_back(std::move(g));
    }
    // "pci:0000:02:00.0" picks a device by its address (the Hardware page, for two cards of one name); else the
    // name pick of device creation.
    const std::string& pick = cfg.device.name;
    const bool by_pci = pick.rfind("pci:", 0) == 0;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    for (size_t k = 0; k < pds.size(); ++k) {
        VkPhysicalDevice cand = pds[k];
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(cand, &p);
        if (by_pci ? f.gpus[k].pci != pick.substr(4) : !device_wanted(p, pick))
            continue;
        uint32_t nf = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(cand, &nf, nullptr);
        std::vector<VkQueueFamilyProperties> qf(nf);
        vkGetPhysicalDeviceQueueFamilyProperties(cand, &nf, qf.data());
        for (uint32_t i = 0; i < nf; ++i) {
            if (!universal_family(qf[i]))
                continue;
            pd = cand;
            f.props = p;
            f.families = qf;
            f.queues = plan_queues(qf.data(), nf, i, requested_vk_queue_count(cfg.device, cfg.nvperf),
                                   cfg.device.transfer_queue_family, kVkMaxQueues);
            break;
        }
        if (pd)
            break;
    }
    if (!pd) {
        why = cfg.device.name.empty() ? "no discrete GPU with a graphics and compute queue"
                                      : "no GPU named like \"" + cfg.device.name + "\" with a graphics and compute queue";
        return false;
    }

    uint32_t ne = 0;
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &ne, nullptr);
    std::vector<VkExtensionProperties> exts(ne);
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &ne, exts.data());
    auto has = [&](const char* e) {
        return std::any_of(exts.begin(), exts.end(),
                           [&](const VkExtensionProperties& x) { return std::strcmp(x.extensionName, e) == 0; });
    };

    // Properties: driver, PCI bus, subgroup sizes.
    {
        VkPhysicalDevicePCIBusInfoPropertiesEXT pci{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
        VkPhysicalDeviceVulkan13Properties p13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
        VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES, &p13};
        f.has_pci = has(VK_EXT_PCI_BUS_INFO_EXTENSION_NAME);
        if (f.has_pci)
            p13.pNext = &pci;
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &drv};
        vkGetPhysicalDeviceProperties2(pd, &p2);
        f.driver_name = drv.driverName;
        f.driver_info = drv.driverInfo;
        f.pci_domain = pci.pciDomain;
        f.pci_bus = pci.pciBus;
        f.pci_device = pci.pciDevice;
        f.pci_function = pci.pciFunction;
        f.subgroup_min = p13.minSubgroupSize;
        f.subgroup_max = p13.maxSubgroupSize;
    }
    // Memory: heaps, types, the driver's budget.
    f.has_budget = has(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT bud{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 mp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
                                              f.has_budget ? &bud : nullptr};
        vkGetPhysicalDeviceMemoryProperties2(pd, &mp2);
        f.mem = mp2.memoryProperties;
        if (f.has_budget)
            std::copy(std::begin(bud.heapBudget), std::end(bud.heapBudget), f.heap_budget);
    }
    f.unified = memory::is_unified_memory_device(f.props, f.mem);

    // Features vkx checks (vk_device_create.cpp) or uses where present.
    VkPhysicalDeviceMeshShaderFeaturesEXT mesh{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
    VkPhysicalDeviceRayQueryFeaturesKHR rq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    VkPhysicalDeviceAccelerationStructureFeaturesKHR as{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    VkPhysicalDeviceDescriptorHeapFeaturesEXT heap{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT};
    VkPhysicalDeviceMapMemoryPlacedFeaturesEXT placed{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_FEATURES_EXT};
    VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT ia64{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT};
    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &v13};
    VkPhysicalDeviceFeatures2 feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v12};
    {
        void** tail = &v13.pNext;
        auto chain = [&](bool ext, auto& s) {
            if (!ext)
                return;
            *tail = &s;
            tail = &s.pNext;
        };
        chain(has(VK_EXT_MESH_SHADER_EXTENSION_NAME), mesh);
        chain(has(VK_KHR_RAY_QUERY_EXTENSION_NAME), rq);
        chain(has(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME), as);
        chain(has(VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME), heap);
        chain(has(VK_EXT_MAP_MEMORY_PLACED_EXTENSION_NAME), placed);
        chain(has(VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME), ia64);
        vkGetPhysicalDeviceFeatures2(pd, &feat);
    }
    const bool native_rt = rq.rayQuery && as.accelerationStructure && v12.bufferDeviceAddress &&
                           has(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
    f.features = {
        {"descriptor_heap", heap.descriptorHeap == VK_TRUE},
        {"mesh_shader", mesh.meshShader == VK_TRUE},
        {"ray_query", rq.rayQuery == VK_TRUE},
        {"acceleration_structure", as.accelerationStructure == VK_TRUE},
        {"ray_tracing_position_fetch", has(VK_KHR_RAY_TRACING_POSITION_FETCH_EXTENSION_NAME)},
        {"pipeline_binary", has(VK_KHR_PIPELINE_BINARY_EXTENSION_NAME)},
        {"graphics_pipeline_library", has(VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME)},
        {"descriptor_buffer", has(VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME)},
        {"timeline_semaphore", v12.timelineSemaphore == VK_TRUE},
        {"buffer_device_address", v12.bufferDeviceAddress == VK_TRUE},
        {"shader_float16", v12.shaderFloat16 == VK_TRUE},
        {"shader_int16", feat.features.shaderInt16 == VK_TRUE},
        {"shader_int64", feat.features.shaderInt64 == VK_TRUE},
        {"shader_float64", feat.features.shaderFloat64 == VK_TRUE},
        {"image_int64_atomics", ia64.shaderImageInt64Atomics == VK_TRUE},
        {"subgroup_size_control", v13.subgroupSizeControl == VK_TRUE},
        {"compute_full_subgroups", v13.computeFullSubgroups == VK_TRUE},
        {"fragment_shading_rate", has(VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME)},
        {"fragment_shader_interlock", has(VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME)},
        {"fragment_shader_barycentric", has(VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME)},
        {"shader_quad_control", has(VK_KHR_SHADER_QUAD_CONTROL_EXTENSION_NAME)},
        {"shader_maximal_reconvergence", has(VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME)},
        {"subgroup_uniform_control_flow", has(VK_KHR_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_EXTENSION_NAME)},
        {"compute_shader_derivatives", has(VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME)},
        {"unified_image_layouts", has(VK_KHR_UNIFIED_IMAGE_LAYOUTS_EXTENSION_NAME)},
        {"memory_budget", f.has_budget},
        {"memory_priority", has(VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME)},
        {"map_memory_placed", placed.memoryMapPlaced && placed.memoryUnmapReserve},
        {"external_memory_fd", has(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME)},
        {"external_memory_dma_buf", has(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME)},
        {"nv_low_latency", has(VK_NV_LOW_LATENCY_2_EXTENSION_NAME)},
        {"amd_anti_lag", has(VK_AMD_ANTI_LAG_EXTENSION_NAME)},
        {"present_id", has(VK_KHR_PRESENT_ID_EXTENSION_NAME) || has(VK_KHR_PRESENT_ID_2_EXTENSION_NAME)},
        {"present_wait", has(VK_KHR_PRESENT_WAIT_EXTENSION_NAME) || has(VK_KHR_PRESENT_WAIT_2_EXTENSION_NAME)},
        {"nv_raw_access_chains", has(VK_NV_RAW_ACCESS_CHAINS_EXTENSION_NAME)},
        {"subgroup_partitioned",
         has(VK_NV_SHADER_SUBGROUP_PARTITIONED_EXTENSION_NAME) || has(VK_EXT_SHADER_SUBGROUP_PARTITIONED_EXTENSION_NAME)},
        {"conservative_rasterization", has(VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME)},
    };

    // A small device to ask what a buffer may use, plain and exportable (GpuMemory::initialize's probes), with the
    // same usage and the same families sharing it.
    std::vector<uint32_t> fams;
    for (uint32_t fam : {f.queues.family, f.queues.compute_family, f.queues.transfer_family})
        if (fam != UINT32_MAX && std::find(fams.begin(), fams.end(), fam) == fams.end())
            fams.push_back(fam);
    const float prio = 1.0f;
    std::vector<VkDeviceQueueCreateInfo> qcis;
    for (uint32_t fam : fams) {
        VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        q.queueFamilyIndex = fam;
        q.queueCount = 1;
        q.pQueuePriorities = &prio;
        qcis.push_back(q);
    }
    std::vector<const char*> dev_exts;
    f.export_fd = has(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
    if (f.export_fd)
        dev_exts.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
    VkPhysicalDeviceAccelerationStructureFeaturesKHR as_on{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    VkPhysicalDeviceVulkan12Features v12_on{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    v12_on.bufferDeviceAddress = v12.bufferDeviceAddress;
    if (native_rt) {
        dev_exts.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
        dev_exts.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
        as_on.accelerationStructure = VK_TRUE;
        v12_on.pNext = &as_on;
    }
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &v12_on};
    dci.queueCreateInfoCount = uint32_t(qcis.size());
    dci.pQueueCreateInfos = qcis.data();
    dci.enabledExtensionCount = uint32_t(dev_exts.size());
    dci.ppEnabledExtensionNames = dev_exts.data();
    VkDevice device = VK_NULL_HANDLE;
    if (const VkResult r = vkCreateDevice(pd, &dci, nullptr, &device); r != VK_SUCCESS) {
        why = "vkCreateDevice failed (" + std::to_string(int(r)) + ")";
        return false;
    }
    memory::CardMemory card;
    card.set_queue_families(f.queues.family, f.queues.compute_family, f.queues.transfer_family);
    memory::Options opt;
    opt.enable_rt_build_inputs = native_rt; // as VkDeviceContext::memory_options
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = 64 << 10;
    bi.usage = memory::mirror_usage_for(opt);
    card.share_between_queues(bi);
    VkBuffer probe = VK_NULL_HANDLE;
    if (vkCreateBuffer(device, &bi, nullptr, &probe) == VK_SUCCESS) {
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, probe, &req);
        vkDestroyBuffer(device, probe, nullptr);
        f.buffer_types = req.memoryTypeBits;
    }
    f.export_types = f.buffer_types;
    if (f.export_fd) {
        VkExternalMemoryBufferCreateInfo ext_bi{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        ext_bi.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        VkBufferCreateInfo ebi = bi;
        ebi.pNext = &ext_bi;
        VkBuffer export_probe = VK_NULL_HANDLE;
        if (vkCreateBuffer(device, &ebi, nullptr, &export_probe) == VK_SUCCESS) {
            VkMemoryRequirements ereq{};
            vkGetBufferMemoryRequirements(device, export_probe, &ereq);
            vkDestroyBuffer(device, export_probe, nullptr);
            f.export_types = ereq.memoryTypeBits;
        }
    }
    vkDestroyDevice(device, nullptr);

    // The choices GpuMemory::initialize and tier_placement make from those masks.
    f.rebar_type = memory::pick_memory_type(
        f.mem, f.buffer_types,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        0, VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    f.twin = memory::pick_twin_types(f.mem, f.buffer_types, f.export_types);
    f.placed = !f.unified && placed.memoryMapPlaced && placed.memoryUnmapReserve;
    f.rtx_compat = rtx_compat::affected(f.props.vendorID, f.props.deviceName);
    f.anr = rtx_compat::anr_supported(f.props.vendorID, f.props.deviceName);
    if (!f.unified) {
        uint32_t dl_heap = 0;
        for (uint32_t t = 0; t < f.mem.memoryTypeCount; ++t)
            if ((f.buffer_types >> t) & 1u && f.mem.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
                dl_heap = f.mem.memoryTypes[t].heapIndex;
                break;
            }
        const uint64_t rebar_sz =
            f.rebar_type != UINT32_MAX ? f.mem.memoryHeaps[f.mem.memoryTypes[f.rebar_type].heapIndex].size : 0;
        const uint64_t dev_sz = f.mem.memoryHeaps[dl_heap].size;
        f.small_bar_host =
            rtx_compat::host_twin(f.rtx_compat, rebar_sz, dev_sz, f.twin.sysmem != UINT32_MAX, f.placed, f.export_fd);
        f.requirements = memory::GpuMemory::check_discrete_requirements(
            f.props.deviceName, placed.memoryMapPlaced && placed.memoryUnmapReserve, rebar_sz, dev_sz, f.export_fd,
            false, f.small_bar_host);
    }
    return true;
}

} // namespace host::gfx
