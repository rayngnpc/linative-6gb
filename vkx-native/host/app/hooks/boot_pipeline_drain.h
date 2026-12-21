#pragma once

// Boot compute-pipeline drain hook (`graphics.boot-pipeline-drain`, gfxPipelineCache_LoadShaderGroupAndDrain
// 0x14374f36c..0x14374f385): replays stock gfxPipelineCache_Dispatch(4, NULL), waits boundedly for the host's
// boot compute compiles into PipelineBinaryStore while the watchdog scope is active and the splash animates,
// then calls stock sysWatchdog_LeaveScope and returns to the caller.

#include "patch_site.h"

#include <cstdint>
#include <functional>
#include <string>

namespace host::app {

void* boot_pipeline_drain_stub_entry() noexcept;
bool boot_pipeline_drain_on_applied(const PatchSite& site, std::string& err);
bool boot_pipeline_drain_hook_applied() noexcept;
uint64_t boot_pipeline_drain_calls() noexcept;

// Test seams for offline stub verification (app_boot_pipeline_drain_test).
void boot_pipeline_drain_set_targets_for_test(uint64_t dispatch_fn, uint64_t leave_scope_fn) noexcept;
void boot_pipeline_drain_set_handler_for_test(std::function<void()> fn);
void boot_pipeline_drain_set_timeout_ms_for_test(uint64_t timeout_ms) noexcept;

} // namespace host::app
