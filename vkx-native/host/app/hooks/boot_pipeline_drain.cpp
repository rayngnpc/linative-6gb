#include "boot_pipeline_drain.h"

#include "diag/diag.h"
#include "gfx/d3d12_xs.h"
#include "guest_hook.h"

#include <atomic>
#include <mutex>
#include <utility>

extern "C" {
void boot_pipeline_drain_stub();
uint64_t boot_pipeline_drain_dispatch_fn = 0;
uint64_t boot_pipeline_drain_leave_scope_fn = 0;
}

namespace host::app {
namespace {

// Stop only if zero boot compute compiles complete for 120 s (no-progress deadline, so cold/fresh boot draining all
// ~1,602 compute programs never fails while making steady progress, while a hung compile stops loudly naming what
// stuck).
constexpr uint64_t kDefaultBootDrainTimeoutMs = 120000;

std::atomic<bool> g_applied{false};
std::atomic<uint64_t> g_calls{0};
std::atomic<uint64_t> g_timeout_ms{kDefaultBootDrainTimeoutMs};
std::mutex g_test_handler_mu;
std::function<void()> g_test_handler;

} // namespace

extern "C" __attribute__((ms_abi)) void boot_pipeline_drain_wait() {
    g_calls.fetch_add(1, std::memory_order_relaxed);
    {
        std::function<void()> handler;
        {
            std::lock_guard lk(g_test_handler_mu);
            handler = g_test_handler;
        }
        if (handler) {
            handler();
            return;
        }
    }
    const uint64_t timeout_ms = g_timeout_ms.load(std::memory_order_relaxed);
    const host::gfx::BootComputeDrainResult r =
        host::gfx::drain_boot_compute_pipelines(nullptr, timeout_ms, /*emit_failure_event=*/false);
    if (!r.ok) {
        char qid[256], qwhy[256];
        const char* reason =
            r.timed_out ? "timeout" : (r.failed > 0 ? "compile_failed" : (r.outstanding > 0 ? "stopped" : "no_device"));
        DIAG_STOP(gfx_boot_compute_drain_failed, 1,
                  "reason=%s outstanding=%zu in_flight=%zu queued=%zu failed=%zu elapsed_ms=%llu "
                  "first_hash=0x%016llx first_id=%s why=%s",
                  reason, r.outstanding, r.in_flight, r.queued, r.failed, static_cast<unsigned long long>(r.elapsed_ms),
                  static_cast<unsigned long long>(r.first_hash), diag::quote(qid, sizeof qid, r.first_id.c_str()),
                  diag::quote(qwhy, sizeof qwhy, r.why.c_str()));
    }
}

void* boot_pipeline_drain_stub_entry() noexcept {
    return reinterpret_cast<void*>(&boot_pipeline_drain_stub);
}

bool boot_pipeline_drain_on_applied(const PatchSite& site, std::string& err) {
    uint64_t dispatch_fn = 0;
    uint64_t leave_scope_fn = 0;
    if (!site.target("pipeline_cache_dispatch", dispatch_fn, err) ||
        !site.target("watchdog_leave_scope", leave_scope_fn, err))
        return false;
    guest_hook_configure();
    boot_pipeline_drain_dispatch_fn = dispatch_fn;
    boot_pipeline_drain_leave_scope_fn = leave_scope_fn;
    host::gfx::set_boot_pipeline_drain_hook_armed(true);
    g_applied.store(true, std::memory_order_release);
    return true;
}

bool boot_pipeline_drain_hook_applied() noexcept {
    return g_applied.load(std::memory_order_acquire);
}

uint64_t boot_pipeline_drain_calls() noexcept {
    return g_calls.load(std::memory_order_acquire);
}

void boot_pipeline_drain_set_targets_for_test(uint64_t dispatch_fn, uint64_t leave_scope_fn) noexcept {
    guest_hook_configure();
    boot_pipeline_drain_dispatch_fn = dispatch_fn;
    boot_pipeline_drain_leave_scope_fn = leave_scope_fn;
}

void boot_pipeline_drain_set_handler_for_test(std::function<void()> fn) {
    std::lock_guard lk(g_test_handler_mu);
    g_test_handler = std::move(fn);
}

void boot_pipeline_drain_set_timeout_ms_for_test(uint64_t timeout_ms) noexcept {
    g_timeout_ms.store(timeout_ms ? timeout_ms : kDefaultBootDrainTimeoutMs, std::memory_order_relaxed);
}

} // namespace host::app
