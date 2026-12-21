#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "os/self.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <execinfo.h>
#include <fcntl.h>
#include <sys/resource.h>
#include <sys/sysinfo.h>
#include <system_error>
#include <unistd.h>

namespace host::os {

std::filesystem::path self_executable() {
    std::error_code error;
    std::filesystem::path p = std::filesystem::read_symlink("/proc/self/exe", error);
    return error ? std::filesystem::path{} : p;
}

bool module_for_address(uint64_t addr, std::string& filename, uint64_t& offset) {
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(addr), &info) == 0 || !info.dli_fname)
        return false;
    const char* slash = std::strrchr(info.dli_fname, '/');
    filename = slash ? slash + 1 : info.dli_fname;
    offset = addr - reinterpret_cast<uint64_t>(info.dli_fbase);
    return true;
}

extern "C" char __executable_start;
extern "C" char etext;

bool host_code_range(uint64_t& lo, uint64_t& hi) {
    lo = reinterpret_cast<uint64_t>(&__executable_start);
    hi = reinterpret_cast<uint64_t>(&etext);
    return hi > lo;
}

uint64_t page_faults() {
    rusage r{};
    if (getrusage(RUSAGE_SELF, &r) != 0)
        return 0;
    return static_cast<uint64_t>(r.ru_minflt + r.ru_majflt);
}

namespace {
// One "Key:   N kB" field of /proc/self/status, in bytes; 0 when absent or unreadable.
uint64_t proc_status_bytes(const char* key) {
    char buf[4096];
    const int fd = ::open("/proc/self/status", O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return 0;
    const ssize_t n = ::read(fd, buf, sizeof buf - 1);
    ::close(fd);
    if (n <= 0)
        return 0;
    buf[n] = 0;
    const char* at = std::strstr(buf, key);
    return at ? std::strtoull(at + std::strlen(key), nullptr, 10) << 10 : 0;
}
} // namespace

uint64_t resident_bytes() {
    return proc_status_bytes("VmRSS:");
}

uint64_t peak_resident_bytes() {
    return proc_status_bytes("VmHWM:");
}

uint64_t resident_anon_bytes() {
    return proc_status_bytes("RssAnon:");
}

uint64_t resident_shmem_bytes() {
    return proc_status_bytes("RssShmem:");
}

uint64_t committed_bytes() {
    return proc_status_bytes("VmData:");
}

int capture_backtrace(void** out, int max_frames) {
    if (!out || max_frames <= 0)
        return 0;
    return ::backtrace(out, max_frames);
}

bool memory_status(MemoryStatus& out) {
    struct sysinfo si{};
    if (::sysinfo(&si) != 0)
        return false;
    const uint64_t unit = si.mem_unit ? static_cast<uint64_t>(si.mem_unit) : 1ULL;
    const uint64_t total_phys = static_cast<uint64_t>(si.totalram) * unit;
    uint64_t free_phys = (static_cast<uint64_t>(si.freeram) + static_cast<uint64_t>(si.bufferram)) * unit;
    if (std::FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        while (std::fgets(line, sizeof(line), f)) {
            if (std::strncmp(line, "MemAvailable:", 13) == 0) {
                unsigned long long kb = 0;
                if (std::sscanf(line + 13, "%llu", &kb) == 1)
                    free_phys = static_cast<uint64_t>(kb) * 1024ULL;
                break;
            }
        }
        std::fclose(f);
    }
    if (free_phys > total_phys)
        free_phys = total_phys;
    out.total_phys = total_phys;
    out.avail_phys = free_phys;
    out.total_pagefile = total_phys + static_cast<uint64_t>(si.totalswap) * unit;
    out.avail_pagefile = free_phys + static_cast<uint64_t>(si.freeswap) * unit;
    return true;
}

bool supports_minidump() noexcept {
    return false;
}

MinidumpResult write_minidump(Fd, void*, uint64_t& bytes_out, int& os_error) noexcept {
    bytes_out = 0;
    os_error = 0;
    return MinidumpResult::unsupported;
}

} // namespace host::os
