// What the performance HUD shows of the device (VkDeviceContext::perf_hud_stats; perf_hud.h).

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "gfx/vk_backend.h"
#include "gfx/vk_present_state.h"

namespace host::gfx {
namespace {

const char* upscaler_name(DlssSrMode mode) {
    switch (mode) {
    case DlssSrMode::Dlaa:
        return "DLAA";
    case DlssSrMode::Quality:
        return "DLSS Quality";
    case DlssSrMode::Balanced:
        return "DLSS Balanced";
    case DlssSrMode::Performance:
        return "DLSS Performance";
    case DlssSrMode::UltraPerformance:
        return "DLSS Ultra Performance";
    case DlssSrMode::Off:
        break;
    }
    return "";
}

// "NVIDIA GeForce RTX 5080" is "RTX 5080" in a footer.
const char* short_adapter(const char* name) {
    for (const char* prefix : {"NVIDIA GeForce ", "NVIDIA ", "AMD Radeon ", "AMD ", "Intel(R) "})
        if (std::strncmp(name, prefix, std::strlen(prefix)) == 0)
            return name + std::strlen(prefix);
    return name;
}

} // namespace

void VkDeviceContext::perf_hud_stats(PerfHudStats& out, bool detail) {
    PerfHudCounts& c = present_->perf_hud_counts;
    auto since = [](const std::atomic<uint64_t>& counter, uint64_t& last) {
        const uint64_t now = counter.load(std::memory_order_relaxed);
        const uint64_t delta = now - last;
        last = now;
        return uint32_t(delta);
    };
    const uint32_t draws = since(close_stats_.draws, c.draws),
                   dispatches = since(close_stats_.dispatches, c.dispatches),
                   lists = since(close_stats_.lists_closed, c.lists),
                   generated = since(present_->generated_presented, c.generated);
    if (detail) {
        PerfHudStats& d = c.detail;
        d.hdr = swapchain_is_hdr10();
        d.vrr = swapchain_is_vrr();
        const uint64_t refresh_ns = present_->display_refresh_ns.load(std::memory_order_relaxed);
        d.refresh_hz = refresh_ns ? 1e9f / float(refresh_ns) : 0.0f;
        d.frame_gen = dlss_fg_active_ ? 1 + dlss_fg_multi_frame_count_ : 1;
        std::snprintf(d.frame_gen_name, sizeof d.frame_gen_name, "%s",
                      frame_gen_hud_label(config_.anr_worker != nullptr, !config_.radeon_fg_dir.empty(),
                                          config_.intel_fg, config_.amd_fg, config_.motion_fg));
        d.render_w = d.render_h = 0;
        d.upscaler[0] = 0;
        if (dlss_sr_active_) {
            d.render_w = dlss_sr_render_w_.load(std::memory_order_acquire);
            d.render_h = dlss_sr_render_h_.load(std::memory_order_acquire);
            const char* label = config_.fsr ? sr_hud_label(config_.fsr, recorded_sr_.load(std::memory_order_relaxed))
                                            : upscaler_name(config_.dlss_sr_mode);
            std::snprintf(d.upscaler, sizeof d.upscaler, "%s", label);
        }
        // The driver's count of this process on the card's main heap, against the budget it gives; without the
        // budget extension, what the host itself has allocated there.
        const memory::CardMemory::Ledger ledger = gpu_memory_.card().ledger();
        d.vram_used = ledger.heap.valid ? ledger.heap.usage : ledger.card_bytes;
        d.vram_budget = ledger.heap.valid ? ledger.heap.budget : 0;
        // The host's own allocations on that heap, by class (memory/card_memory.h MemClass).
        auto of = [&](memory::MemClass cls) { return ledger.device_bytes[size_t(cls)]; };
        d.vram_textures = of(memory::MemClass::Texture) + of(memory::MemClass::Streamed);
        d.vram_targets = of(memory::MemClass::Target);
        d.vram_buffers = of(memory::MemClass::Pages) + of(memory::MemClass::Shared);
        d.vram_host = of(memory::MemClass::Internal);
        d.vram_paged_out = ledger.paged_out(); // on amdgpu the kernel's eviction count, steering or not
        d.vram_over_budget = ledger.over_budget();
        if (!d.adapter[0]) {
            std::snprintf(d.adapter, sizeof d.adapter, "%s", short_adapter(gpu_name_.c_str()));
            VkPhysicalDeviceDriverProperties driver{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
            VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &driver};
            vkGetPhysicalDeviceProperties2(phys_, &props);
            std::snprintf(d.driver, sizeof d.driver, "%s", driver.driverInfo);
            perf_hud_version(std::getenv("NATIV64_VERSION"), d.version);
        }
    }
    const PerfHudStats& d = c.detail;
    out.hdr = d.hdr, out.vrr = d.vrr, out.refresh_hz = d.refresh_hz, out.frame_gen = d.frame_gen;
    std::memcpy(out.frame_gen_name, d.frame_gen_name, sizeof out.frame_gen_name);
    out.render_w = d.render_w, out.render_h = d.render_h;
    std::memcpy(out.upscaler, d.upscaler, sizeof out.upscaler);
    out.vram_used = d.vram_used, out.vram_budget = d.vram_budget;
    out.vram_textures = d.vram_textures, out.vram_targets = d.vram_targets;
    out.vram_buffers = d.vram_buffers, out.vram_host = d.vram_host;
    out.vram_paged_out = d.vram_paged_out, out.vram_over_budget = d.vram_over_budget;
    std::memcpy(out.adapter, d.adapter, sizeof out.adapter);
    std::memcpy(out.driver, d.driver, sizeof out.driver);
    std::memcpy(out.version, d.version, sizeof out.version);
    out.draws = draws, out.dispatches = dispatches, out.lists = lists;
    out.presented = 1 + generated;
}

} // namespace host::gfx
