// Process-level introspection, resource limits, sandbox verification, and lock-inheritance handoff.
#pragma once

#include "os/file.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

namespace host::os {

// Open file descriptor / kernel handle count of this process (Linux /proc/self/fd; Windows GetProcessHandleCount).
std::optional<uint64_t> open_handle_count();

// Count of mapped virtual memory regions in this process (Linux /proc/self/maps; Windows returns 0 because
// max_vma_count() == 0 and walking 300k+ VADs via VirtualQuery stalls the kernel address-space lock).
uint64_t vma_count();

// System limit on mapped virtual memory regions (Linux /proc/sys/vm/max_map_count; Windows 0 = no fixed cap; commit
// pressure is tracked via os::committed_bytes() against os::memory_status().total_pagefile instead).
uint64_t max_vma_count();

// Default Vulkan queue count for this OS: 1 on Windows WDDM (cross-queue timeline semaphore overhead costs
// ~0.60-0.72 ms/present with zero q0 <-> q1/q2 GPU overlap), 3 on Linux.
uint32_t default_vk_queue_count() noexcept;

// Raises the soft open-file-descriptor limit to the hard limit when restricted (Linux RLIMIT_NOFILE; Windows no-op).
void raise_open_file_limit();

// Reports whether thread `tid` is parked in the exit-stop handler, running, gone, or unknown (used by
// --test-outside-gate-thread).
const char* thread_parked_state(uint32_t tid);

// Verifies the process is running inside the launcher's offline sandbox (Linux: read-only root + package mounts and
// loopback-only network namespace; Windows: AppContainer token). Sets `why` on failure.
bool verify_sandbox(const std::filesystem::path& package_dir, std::string& why);

// Attempts a TCP connect to `host_ip:port` for sandbox network probes. Returns true if connected; sets `detail` to
// "connected" or the OS error description. On Windows, loads ws2_32.dll lazily only when called.
bool probe_tcp_connect(const std::string& host_ip, uint16_t port, std::string& detail);

// Enumerates open inherited descriptors (Linux fds 0..1023 excluding host-owned ones; Windows no-op).
void list_open_caller_fds(bool (*is_host_fd)(Fd), void (*cb)(int index, const char* kind, bool inert));

// Exports an open exclusive lock file descriptor/handle for inheritance across child exec/spawn (sets `env_var`).
bool export_lock_for_exec(Fd fd, const char* env_var);

// Adopts an inherited exclusive lock named by `env_var`, verifying it refers to `lock_path` and holds an exclusive
// lock, then marks it non-inheritable again. Returns kNoFd on failure; sets `cloexec_failed` if clearing inheritance
// failed after verification.
Fd adopt_inherited_lock(const std::filesystem::path& lock_path, const char* env_var, bool& cloexec_failed);

} // namespace host::os
