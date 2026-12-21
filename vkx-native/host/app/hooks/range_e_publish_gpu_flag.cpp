#include "range_e_publish_gpu_flag.h"

#include "gfx/d3d12_xs.h"
#include "guest_hook.h"

#include <atomic>
#include <mutex>
#include <utility>

extern "C" {
void range_e_publish_gpu_flag_stub();
void gpu_sync_alloc_cell_stub();
uint64_t range_e_publish_gpu_flag_cell_ptr = 0;
uint64_t range_e_publish_gpu_flag_gen_ptr = 0;
uint64_t gpu_sync_alloc_cell_table_ptr = 0;
}

namespace host::app {
namespace {

// RVAs of sync/marker pointer globals in title.exe:
//   - gfx_gpu_sync_cells    (0x1475e6ef8, 128 x uint64_t allocated at 0x142478a57)
//   - gfx_gpu_marker_frames (0x1475df268, 0xd8-byte CPU-read GPU progress markers allocated at 0x145cabb50)
constexpr uint64_t kGfxGpuSyncCellsRva = 0x75e6ef8ull;
constexpr uint64_t kGfxGpuMarkerFramesRva = 0x75df268ull;

std::atomic<bool> g_applied{false};
std::atomic<uint64_t> g_calls{0};
std::mutex g_test_handler_mu;
std::function<void(uint64_t, uint64_t)> g_test_handler;

std::atomic<bool> g_alloc_applied{false};
std::atomic<uint64_t> g_alloc_calls{0};
std::mutex g_alloc_handler_mu;
std::function<void(uint32_t, uint64_t)> g_alloc_handler;

} // namespace

extern "C" __attribute__((ms_abi)) void range_e_publish_gpu_flag_host(uint64_t cell_va, uint64_t generation) {
    g_calls.fetch_add(1, std::memory_order_relaxed);
    {
        std::function<void(uint64_t, uint64_t)> handler;
        {
            std::lock_guard lk(g_test_handler_mu);
            handler = g_test_handler;
        }
        if (handler) {
            handler(cell_va, generation);
            return;
        }
    }
    host::gfx::publish_frame_flag(cell_va, generation);
}

extern "C" __attribute__((ms_abi)) void gpu_sync_alloc_cell_host(uint32_t cell_idx, uint64_t cell_va) {
    g_alloc_calls.fetch_add(1, std::memory_order_relaxed);
    {
        std::function<void(uint32_t, uint64_t)> handler;
        {
            std::lock_guard lk(g_alloc_handler_mu);
            handler = g_alloc_handler;
        }
        if (handler) {
            handler(cell_idx, cell_va);
            return;
        }
    }
    host::gfx::reset_sync_cell(cell_idx, cell_va);
}

void* range_e_publish_gpu_flag_stub_entry() noexcept {
    return reinterpret_cast<void*>(&range_e_publish_gpu_flag_stub);
}

bool range_e_publish_gpu_flag_on_applied(const PatchSite& site, std::string& err) {
    uint64_t flag_cell_ptr = 0;
    uint64_t generation_ptr = 0;
    if (!site.target("flag_cell_ptr", flag_cell_ptr, err) || !site.target("generation", generation_ptr, err))
        return false;
    guest_hook_configure();
    range_e_publish_gpu_flag_cell_ptr = flag_cell_ptr;
    range_e_publish_gpu_flag_gen_ptr = generation_ptr;
    const uint64_t sync_cells_ptr = gpu_sync_alloc_cell_table_ptr
                                        ? gpu_sync_alloc_cell_table_ptr
                                        : (site.image_base ? (site.image_base + kGfxGpuSyncCellsRva) : 0);
    const uint64_t marker_frames_ptr = site.image_base ? (site.image_base + kGfxGpuMarkerFramesRva) : 0;
    host::gfx::bind_guest_sync_globals(reinterpret_cast<const uint64_t*>(sync_cells_ptr),
                                       reinterpret_cast<const uint64_t*>(flag_cell_ptr),
                                       reinterpret_cast<const uint64_t*>(marker_frames_ptr));
    g_applied.store(true, std::memory_order_release);
    return true;
}

bool range_e_publish_gpu_flag_hook_applied() noexcept {
    return g_applied.load(std::memory_order_acquire);
}

uint64_t range_e_publish_gpu_flag_calls() noexcept {
    return g_calls.load(std::memory_order_acquire);
}

void* gpu_sync_alloc_cell_stub_entry() noexcept {
    return reinterpret_cast<void*>(&gpu_sync_alloc_cell_stub);
}

bool gpu_sync_alloc_cell_on_applied(const PatchSite& site, std::string& err) {
    uint64_t sync_cells_ptr = 0;
    if (!site.target("sync_cells_ptr", sync_cells_ptr, err))
        return false;
    guest_hook_configure();
    gpu_sync_alloc_cell_table_ptr = sync_cells_ptr;
    const uint64_t marker_frames_ptr = site.image_base ? (site.image_base + kGfxGpuMarkerFramesRva) : 0;
    host::gfx::bind_guest_sync_globals(reinterpret_cast<const uint64_t*>(sync_cells_ptr),
                                       reinterpret_cast<const uint64_t*>(range_e_publish_gpu_flag_cell_ptr),
                                       reinterpret_cast<const uint64_t*>(marker_frames_ptr));
    g_alloc_applied.store(true, std::memory_order_release);
    return true;
}

bool gpu_sync_alloc_cell_hook_applied() noexcept {
    return g_alloc_applied.load(std::memory_order_acquire);
}

uint64_t gpu_sync_alloc_cell_calls() noexcept {
    return g_alloc_calls.load(std::memory_order_acquire);
}

void range_e_publish_gpu_flag_set_targets_for_test(uint64_t flag_cell_ptr, uint64_t generation_ptr) noexcept {
    guest_hook_configure();
    range_e_publish_gpu_flag_cell_ptr = flag_cell_ptr;
    range_e_publish_gpu_flag_gen_ptr = generation_ptr;
}

void range_e_publish_gpu_flag_set_handler_for_test(std::function<void(uint64_t, uint64_t)> fn) {
    std::lock_guard lk(g_test_handler_mu);
    g_test_handler = std::move(fn);
}

void gpu_sync_alloc_cell_set_target_for_test(uint64_t sync_cells_ptr) noexcept {
    guest_hook_configure();
    gpu_sync_alloc_cell_table_ptr = sync_cells_ptr;
}

void gpu_sync_alloc_cell_set_handler_for_test(std::function<void(uint32_t, uint64_t)> fn) {
    std::lock_guard lk(g_alloc_handler_mu);
    g_alloc_handler = std::move(fn);
}

} // namespace host::app
