// The running process's own executable, loaded host modules, and basic process counters.
#pragma once

#include "os/file.h"

#include <cstdint>
#include <filesystem>
#include <string>

namespace host::os {

// The absolute path of this process's executable, or an empty path when the OS cannot say.
std::filesystem::path self_executable();

// If `addr` lies in a host executable or shared library, fills `filename` (basename) and `offset` from its base and
// returns true.
bool module_for_address(uint64_t addr, std::string& filename, uint64_t& offset);
// Address span [lo, hi) of the host binary image containing the host's own code (executable on Linux, impl DLL on
// Windows).
bool host_code_range(uint64_t& lo, uint64_t& hi);

// Cumulative page faults (minor + major) taken by this process so far.
uint64_t page_faults();
// This process's resident memory now, in bytes (Linux VmRSS; Windows the working set); 0 when the OS cannot say.
uint64_t resident_bytes();
// This process's peak resident memory so far, in bytes (Linux VmHWM; Windows PeakWorkingSetSize); 0 when unavailable.
uint64_t peak_resident_bytes();
// The anonymous and the shared-memory part of resident_bytes() (Linux RssAnon and RssShmem: shmem holds memfd pages
// such as the guest frame file); 0 when the OS cannot say.
uint64_t resident_anon_bytes();
uint64_t resident_shmem_bytes();
// Private memory this process has committed now, in bytes (Windows its commit charge, PrivateUsage; Linux VmData); 0
// when the OS cannot say.
uint64_t committed_bytes();

// Captures up to `max_frames` return addresses from the current call stack into `out`; returns count written.
int capture_backtrace(void** out, int max_frames);

struct MemoryStatus {
    uint64_t total_phys = 0;
    uint64_t avail_phys = 0;
    uint64_t total_pagefile = 0;
    uint64_t avail_pagefile = 0;
};
// Host physical and pagefile memory totals/availability.
bool memory_status(MemoryStatus& out);

enum class MinidumpResult : uint8_t {
    written,     // dump written to `file` (`bytes_out` holds its final size)
    unsupported, // this OS or launch context does not provide an out-of-process minidump helper
    failed,      // DbgHelp or file I/O failed (`os_error` holds GetLastError() / HRESULT)
};

// Out-of-process minidump pipe hand-off (Windows vkx-launch -> child): "<req_write_hex>,<ack_read_hex>".
// MiniDumpWriteDump must run in a separate process (in-process calls suspend all other threads first and deadlock on
// LdrpLoaderLock/RtlpHeapLock if any suspended thread is initializing or allocating).
inline constexpr const char* kMinidumpPipeEnvVar = "VKX_MINIDUMP_PIPE";

struct MinidumpRequest {
    uint32_t pid = 0;
    uint32_t faulting_tid = 0;
    uint64_t file_handle = 0;        // child's HANDLE for the open output stop.dmp file
    uint64_t exception_pointers = 0; // child's PEXCEPTION_POINTERS (valid in child VA space), or 0
};

struct MinidumpReply {
    uint64_t bytes = 0;
    uint32_t ok = 0;
    uint32_t os_error = 0;
};

// True when an out-of-process minidump helper is available (Windows under vkx-launch), false otherwise (Linux).
bool supports_minidump() noexcept;
// Writes a small crash minidump (thread stacks, module list, handle data; never full memory) of the current process
// to `file`. `exception_pointers` is an optional Windows EXCEPTION_POINTERS*.
MinidumpResult write_minidump(Fd file, void* exception_pointers, uint64_t& bytes_out, int& os_error) noexcept;

} // namespace host::os
