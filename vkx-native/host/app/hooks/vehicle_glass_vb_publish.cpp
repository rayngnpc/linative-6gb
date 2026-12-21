#include "vehicle_glass_vb_publish.h"

#include "game_events.h"
#include "guest_grc_layout.h"

#include <atomic>
#include <cstddef>
#include <mutex>

extern "C" {
void vehicle_glass_vb_initial_stub();
void vehicle_glass_vb_rebuild_stub();
void vehicle_glass_vb_tracked_stub();

uint64_t vehicle_glass_vb_initial_resume = 0;
uint64_t vehicle_glass_vb_initial_site = 0;
uint64_t vehicle_glass_vb_rebuild_site = 0;
uint64_t vehicle_glass_vb_tracked_site = 0;
} // extern "C"

namespace {

// CVehicleGlassVertexBuffer wrapper layout (verified: 0x140f83bd0 / 0x140ef5f67, read):
//   +0x18: void* cpu_data (backing memory in Streaming Arena)
//   +0x20: grcBuffer* grc_buffer (memory at +0x18, element_count at +0x08, element_stride_packed at +0x0c)
constexpr size_t kVbWrapperGrcBufferOff = 0x20;

std::atomic<uint64_t> g_vg_publish_calls{0};
std::atomic<uint64_t> g_vg_publish_bytes{0};

std::mutex g_vg_test_mu;
std::atomic<bool> g_vg_has_test_handler{false};
host::app::VehicleGlassVbPublishHandler g_vg_test_handler;

void publish_vb_span(uint64_t cpu_va, uint64_t bytes, uint64_t site) noexcept {
    if (!cpu_va || !bytes)
        return;
    g_vg_publish_calls.fetch_add(1, std::memory_order_relaxed);
    g_vg_publish_bytes.fetch_add(bytes, std::memory_order_relaxed);
    if (__builtin_expect(g_vg_has_test_handler.load(std::memory_order_acquire), 0)) {
        host::app::VehicleGlassVbPublishHandler fn;
        {
            std::lock_guard lk(g_vg_test_mu);
            fn = g_vg_test_handler;
        }
        if (fn) {
            fn(cpu_va, bytes, site);
            return;
        }
    }
    host::app::game_events_publish_arena_write(cpu_va, bytes, site);
}

} // namespace

extern "C" __attribute__((ms_abi)) void vehicle_glass_vb_publish_host(uint64_t component, uint64_t wrapper_off,
                                                                      uint64_t site) noexcept {
    if (!component)
        return;
    uint64_t vb_wrapper = 0;
    if (!host::app::guest_grc::safe_read_field(component + wrapper_off, vb_wrapper) || !vb_wrapper)
        return;
    uint64_t grc_buf = 0;
    if (!host::app::guest_grc::safe_read_field(vb_wrapper + kVbWrapperGrcBufferOff, grc_buf) || !grc_buf)
        return;
    const uint64_t cpu_va = host::app::guest_grc::safe_read_backing_va(grc_buf);
    const uint64_t bytes = host::app::guest_grc::safe_read_backing_bytes(grc_buf);
    publish_vb_span(cpu_va, bytes, site);
}

namespace host::app {

void* vehicle_glass_vb_initial_entry() {
    return reinterpret_cast<void*>(&vehicle_glass_vb_initial_stub);
}
void* vehicle_glass_vb_rebuild_entry() {
    return reinterpret_cast<void*>(&vehicle_glass_vb_rebuild_stub);
}
void* vehicle_glass_vb_tracked_entry() {
    return reinterpret_cast<void*>(&vehicle_glass_vb_tracked_stub);
}

bool vehicle_glass_vb_initial_on_applied(const PatchSite& p, std::string&) {
    vehicle_glass_vb_initial_resume = p.resume;
    vehicle_glass_vb_initial_site = p.site;
    return true;
}

bool vehicle_glass_vb_rebuild_on_applied(const PatchSite& p, std::string&) {
    vehicle_glass_vb_rebuild_site = p.site;
    return true;
}

bool vehicle_glass_vb_tracked_on_applied(const PatchSite& p, std::string&) {
    vehicle_glass_vb_tracked_site = p.site;
    return true;
}

void vehicle_glass_vb_set_publish_handler_for_test(VehicleGlassVbPublishHandler fn) {
    std::lock_guard lk(g_vg_test_mu);
    g_vg_test_handler = std::move(fn);
    g_vg_has_test_handler.store(static_cast<bool>(g_vg_test_handler), std::memory_order_release);
}

void vehicle_glass_vb_bind_for_test(uint64_t initial_resume, uint64_t initial_site, uint64_t rebuild_site,
                                    uint64_t tracked_site) {
    vehicle_glass_vb_initial_resume = initial_resume;
    vehicle_glass_vb_initial_site = initial_site;
    vehicle_glass_vb_rebuild_site = rebuild_site;
    vehicle_glass_vb_tracked_site = tracked_site;
}

uint64_t vehicle_glass_vb_publish_calls() {
    return g_vg_publish_calls.load(std::memory_order_relaxed);
}

uint64_t vehicle_glass_vb_publish_bytes() {
    return g_vg_publish_bytes.load(std::memory_order_relaxed);
}

} // namespace host::app
