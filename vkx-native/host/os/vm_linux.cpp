#include "os/vm.h"
#include "os/vm_internal.h"

#include <algorithm>
#include <cerrno>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <linux/falloc.h>
#include <sys/mman.h>
#include <sys/uio.h>
#include <unistd.h>

namespace host::os {

void* map_zeroed(size_t bytes) {
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) {
        vm_os::fail(VmResult::refused);
        return nullptr;
    }
    return p;
}

void* map_zeroed_low32(size_t bytes) {
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
    if (p == MAP_FAILED) {
        vm_os::fail(VmResult::refused);
        return nullptr;
    }
    return p;
}

void* map_zeroed_in_range(uint64_t min_addr, uint64_t max_addr, size_t bytes, size_t align) {
    if (bytes == 0 || min_addr >= max_addr || (align != 0 && (align & (align - 1)) != 0))
        return nullptr;
    const uint64_t step = std::max<uint64_t>(align ? align : kVmPage, kVmPage);
    const uint64_t lo = (min_addr + step - 1) & ~(step - 1);
    if (lo >= max_addr || bytes > max_addr - lo)
        return nullptr;
    for (uint64_t a = lo; a + bytes <= max_addr; a += step) {
        void* p = mmap(reinterpret_cast<void*>(a), bytes, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0);
        if (p == reinterpret_cast<void*>(a))
            return p;
        if (p != MAP_FAILED)
            munmap(p, bytes);
        if (max_addr - a < step)
            break;
    }
    return nullptr;
}

void unmap(void* p, size_t bytes) {
    if (p)
        munmap(p, bytes);
}

namespace {

int prot_of(Access a) {
    switch (a) {
    case Access::none:
        return PROT_NONE;
    case Access::read:
        return PROT_READ;
    case Access::read_write:
        return PROT_READ | PROT_WRITE;
    case Access::execute:
        return PROT_EXEC;
    case Access::read_execute:
        return PROT_READ | PROT_EXEC;
    case Access::read_write_execute:
        return PROT_READ | PROT_WRITE | PROT_EXEC;
    }
    return PROT_NONE;
}

void* at(uint64_t addr) {
    return reinterpret_cast<void*>(addr);
}

// Reserved, inaccessible, no swap charged: what every window and every released range is.
bool map_reserved(uint64_t addr, uint64_t bytes, int fixed) {
    void* p = mmap(at(addr), bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | fixed, -1, 0);
    if (p == at(addr))
        return true;
    if (p != MAP_FAILED) { // a kernel without MAP_FIXED_NOREPLACE placed it elsewhere
        munmap(p, bytes);
        errno = EEXIST;
    }
    return false;
}

} // namespace

VmResult vm_os::fail(VmResult r) {
    set_error(errno);
    return r;
}

VmResult vm_os::reserve_window(uint64_t base, uint64_t size, bool) {
    if (map_reserved(base, size, MAP_FIXED_NOREPLACE))
        return VmResult::ok;
    return fail(errno == EEXIST ? VmResult::taken : VmResult::refused);
}

VmResult vm_os::free_window(uint64_t base, uint64_t size) {
    return munmap(at(base), size) == 0 ? VmResult::ok : fail(VmResult::refused);
}

VmResult vm_os::commit(uint64_t addr, uint64_t bytes, Access access) {
    void* p = mmap(at(addr), bytes, prot_of(access), MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    return p != MAP_FAILED ? VmResult::ok : fail(VmResult::refused);
}

VmResult vm_os::map_view(uint64_t addr, uint64_t bytes, Fd section, uint64_t offset, Access access) {
    void* p = mmap(at(addr), bytes, prot_of(access), MAP_SHARED | MAP_FIXED, section, static_cast<off_t>(offset));
    return p != MAP_FAILED ? VmResult::ok : fail(VmResult::refused);
}

VmResult vm_os::map_view_granules(uint64_t addr, uint64_t bytes, Fd section, uint64_t offset, Access access) {
    return vm_os::map_view(addr, bytes, section, offset,
                           access); // a later MAP_FIXED splits the mapping wherever it lands
}

VmResult vm_os::release(uint64_t addr, uint64_t bytes) {
    return map_reserved(addr, bytes, MAP_FIXED) ? VmResult::ok : fail(VmResult::refused);
}

VmResult vm_os::protect(uint64_t addr, uint64_t bytes, Access access) {
    return mprotect(at(addr), bytes, prot_of(access)) == 0 ? VmResult::ok : fail(VmResult::refused);
}

Fd create_section(const char* name, uint64_t bytes) {
    const int fd = memfd_create(name, MFD_CLOEXEC);
    if (fd < 0) {
        vm_os::fail(VmResult::refused);
        return kNoFd;
    }
    if (ftruncate(fd, static_cast<off_t>(bytes)) != 0) {
        vm_os::fail(VmResult::refused);
        ::close(fd);
        return kNoFd;
    }
    return fd;
}

void* map_view_anywhere(Fd section, uint64_t offset, uint64_t bytes, Access access) {
    void* p = mmap(nullptr, bytes, prot_of(access), MAP_SHARED, section, static_cast<off_t>(offset));
    if (p != MAP_FAILED)
        return p;
    vm_os::fail(VmResult::refused);
    return nullptr;
}

void unmap_view(void* view, uint64_t bytes) {
    if (view)
        munmap(view, bytes);
}

void* map_runs_anywhere(Fd section, std::span<const SectionRun> runs, uint64_t bytes, uint64_t align) {
    align = std::max<uint64_t>(align, kVmPage);
    if (runs.size() == 1 && runs[0].bytes == bytes && align <= kVmPage)
        return map_view_anywhere(section, runs[0].offset, bytes, Access::read_write);
    const uint64_t size = (bytes + align - 1) & ~(align - 1);
    const uint64_t total = size + align - kVmPage; // room to find an aligned base in
    void* raw_ptr = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw_ptr == MAP_FAILED) {
        vm_os::fail(VmResult::refused);
        return nullptr;
    }
    const uintptr_t raw = reinterpret_cast<uintptr_t>(raw_ptr);
    const uintptr_t aligned = (raw + align - 1) & ~(align - 1);
    if (aligned > raw)
        munmap(raw_ptr, aligned - raw);
    const uintptr_t end = aligned + size;
    if (raw + total > end)
        munmap(reinterpret_cast<void*>(end), (raw + total) - end);
    uint64_t dst = aligned;
    for (const SectionRun& run : runs) {
        if (mmap(reinterpret_cast<void*>(dst), run.bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, section,
                 static_cast<off_t>(run.offset)) == MAP_FAILED) {
            vm_os::fail(VmResult::refused);
            munmap(reinterpret_cast<void*>(aligned), size);
            return nullptr;
        }
        dst += run.bytes;
    }
    return reinterpret_cast<void*>(aligned);
}

void unmap_runs(void* base, uint64_t bytes) {
    if (base)
        munmap(base, bytes);
}

bool read_memory(uint64_t addr, void* out, size_t bytes) {
    iovec local{out, bytes};
    iovec remote{reinterpret_cast<void*>(addr), bytes};
    return process_vm_readv(getpid(), &local, 1, &remote, 1, 0) == static_cast<ssize_t>(bytes);
}

void* reserve_inaccessible(uint64_t at, size_t bytes) {
    void* p = mmap(reinterpret_cast<void*>(at), bytes, PROT_NONE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | (at ? MAP_FIXED_NOREPLACE : 0), -1, 0);
    if (p == MAP_FAILED) {
        vm_os::fail(VmResult::refused);
        return nullptr;
    }
    if (at && p != reinterpret_cast<void*>(at)) { // a kernel without MAP_FIXED_NOREPLACE took it as a hint
        munmap(p, bytes);
        vm_os::set_error(EEXIST);
        return nullptr;
    }
    return p;
}

void* reserve_inaccessible_in_range(uint64_t min_addr, uint64_t max_addr, size_t bytes, size_t align) {
    if (bytes == 0 || min_addr >= max_addr || (align != 0 && (align & (align - 1)) != 0)) {
        vm_os::set_error(EINVAL);
        return nullptr;
    }
    const uint64_t step = std::max<uint64_t>(align ? align : kVmPage, kVmPage);
    const uint64_t lo = (min_addr + step - 1) & ~(step - 1);
    if (lo < min_addr || lo >= max_addr || bytes > max_addr - lo) {
        vm_os::set_error(EINVAL);
        return nullptr;
    }
    int last_err = ENOMEM;
    for (uint64_t a = lo; a + bytes <= max_addr; a += step) {
        void* p = mmap(reinterpret_cast<void*>(a), bytes, PROT_NONE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0);
        if (p == reinterpret_cast<void*>(a))
            return p;
        if (p != MAP_FAILED) {
            munmap(p, bytes);
            last_err = EEXIST;
        } else {
            last_err = errno;
        }
        if (max_addr - a < step)
            break;
    }
    vm_os::set_error(last_err);
    return nullptr;
}

bool punch_hole(Fd section, uint64_t offset, uint64_t bytes) {
    return fallocate(section, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, static_cast<off_t>(offset),
                     static_cast<off_t>(bytes)) == 0;
}

bool exclude_from_dumps(void* p, uint64_t bytes) {
    return madvise(p, bytes, MADV_DONTDUMP) == 0;
}

bool create_frame_section(const char* name, uint64_t bytes, FrameSection& out) {
    const int fd = memfd_create(name, MFD_CLOEXEC | MFD_ALLOW_SEALING);
    if (fd < 0) {
        vm_os::fail(VmResult::refused);
        return false;
    }
    // Sealed at its one size: /dev/udmabuf takes only a memfd sealed against shrinking. Punching stays allowed.
    void* host = MAP_FAILED;
    if (ftruncate(fd, static_cast<off_t>(bytes)) != 0 ||
        fcntl(fd, F_ADD_SEALS, F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL) != 0 ||
        (host = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_NORESERVE, fd, 0)) == MAP_FAILED) {
        vm_os::fail(VmResult::refused);
        ::close(fd);
        return false;
    }
    // Kept out of core dumps: a crash would otherwise dump the whole sparse file (128 GiB read as zeros) through a core
    // pipe handler, which RLIMIT_CORE 0 does not stop.
    madvise(host, bytes, MADV_DONTDUMP);
    out = {fd, static_cast<uint8_t*>(host), bytes};
    return true;
}

bool commit_frames(const FrameSection&, uint64_t, uint64_t) {
    return true; // a memfd's pages arrive when first touched
}

bool zero_frames(const FrameSection& section, uint64_t offset, uint64_t bytes) {
    if (fallocate(section.fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, static_cast<off_t>(offset),
                  static_cast<off_t>(bytes)) == 0)
        return true;
    vm_os::fail(VmResult::refused);
    return false;
}

bool discard_frames(const FrameSection& section, uint64_t offset, uint64_t bytes) {
    if (bytes == 0)
        return true;
    if (section.fd == kNoFd || (offset % kVmGranularity) != 0 || (bytes % kVmGranularity) != 0 ||
        offset > section.bytes || bytes > section.bytes - offset) {
        vm_os::set_error(EINVAL);
        return false;
    }
    if (fallocate(section.fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, static_cast<off_t>(offset),
                  static_cast<off_t>(bytes)) == 0)
        return true;
    vm_os::fail(VmResult::refused);
    return false;
}

VmRegion query(uint64_t addr) {
    VmRegion out;
    FILE* maps = std::fopen("/proc/self/maps", "re");
    if (!maps)
        return out;
    // Lines are sorted by address: the free gap around addr runs from the end of the line before it to the next start.
    uint64_t gap_lo = 0, gap_hi = UINT64_MAX;
    char line[512];
    while (std::fgets(line, sizeof line, maps)) {
        uint64_t lo = 0, hi = 0;
        char perms[8] = {};
        char path[256] = {};
        const int fields = std::sscanf(line, "%" SCNx64 "-%" SCNx64 " %7s %*s %*s %*s %255s", &lo, &hi, perms, path);
        if (fields < 3)
            continue;
        if (hi <= addr) {
            gap_lo = hi;
            continue;
        }
        if (lo > addr) {
            gap_hi = lo;
            break;
        }
        out.base = lo;
        out.alloc_base = lo;
        out.size = hi - lo;
        const bool r = perms[0] == 'r', w = perms[1] == 'w', x = perms[2] == 'x';
        out.access = x ? (w ? Access::read_write_execute : (r ? Access::read_execute : Access::execute))
                       : (w ? Access::read_write : (r ? Access::read : Access::none));
        out.state = perms[3] == 's'              ? VmState::mapped
                    : out.access == Access::none ? VmState::reserved
                                                 : VmState::committed;
        out.is_image = (fields >= 4 && path[0] == '/');
        std::fclose(maps);
        return out;
    }
    std::fclose(maps);
    out.base = gap_lo;
    out.size = gap_hi - gap_lo;
    return out;
}

std::string describe_va_occupants(uint64_t min_addr, uint64_t max_addr, size_t max_entries) {
    if (min_addr >= max_addr)
        return "none";
    FILE* maps = std::fopen("/proc/self/maps", "re");
    if (!maps)
        return "unknown";
    std::vector<vm_os::VaOccupant> items;
    uint64_t max_free = 0;
    uint64_t cursor = min_addr;
    char line[512];
    while (std::fgets(line, sizeof line, maps)) {
        uint64_t lo = 0, hi = 0;
        char perms[8] = {};
        char path[256] = {};
        const int fields = std::sscanf(line, "%" SCNx64 "-%" SCNx64 " %7s %*s %*s %*s %255s", &lo, &hi, perms, path);
        if (fields < 3 || hi <= min_addr)
            continue;
        if (lo >= max_addr)
            break;
        if (lo > cursor) {
            const uint64_t gap = lo - cursor;
            if (gap > max_free)
                max_free = gap;
        }
        const uint64_t clo = lo < min_addr ? min_addr : lo;
        const uint64_t chi = hi > max_addr ? max_addr : hi;
        const uint64_t csz = chi > clo ? chi - clo : 0;
        if (csz > 0) {
            std::string owner;
            const char* kind = "private";
            if (fields >= 4 && path[0] != '\0') {
                const char* slash = std::strrchr(path, '/');
                owner = slash ? slash + 1 : path;
                kind = path[0] == '/' ? "image" : "mapped";
            } else if (perms[3] == 's') {
                owner = "mapped";
                kind = "mapped";
            } else {
                const bool any_access = perms[0] == 'r' || perms[1] == 'w' || perms[2] == 'x';
                owner = "private";
                kind = any_access ? "comm" : "resv";
            }
            if (!items.empty() && items.back().base + items.back().bytes == clo && items.back().owner == owner) {
                items.back().bytes += csz;
                if (std::strcmp(kind, "comm") == 0)
                    items.back().kind = "comm";
            } else {
                items.push_back({clo, csz, std::move(owner), kind});
            }
        }
        if (chi > cursor)
            cursor = chi;
    }
    std::fclose(maps);
    if (max_addr > cursor) {
        const uint64_t gap = max_addr - cursor;
        if (gap > max_free)
            max_free = gap;
    }
    return vm_os::format_va_occupants(std::move(items), max_free, max_entries);
}

void* alloc_private_64k(void* hint, size_t size, Access access, bool commit, std::span<const VmRange> avoid) {
    const int prot = commit ? prot_of(access) : PROT_NONE;
    if (hint) {
        const uintptr_t h = reinterpret_cast<uintptr_t>(hint) & ~(kVmGranularity - 1ULL);
        if (overlaps_any(h, size, avoid))
            return nullptr;
        void* p = ::mmap(reinterpret_cast<void*>(h), size, prot, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) {
            const uintptr_t pa = reinterpret_cast<uintptr_t>(p);
            if ((pa & (kVmGranularity - 1ULL)) == 0 && !overlaps_any(pa, size, avoid))
                return p;
            ::munmap(p, size);
        }
    }
    uint64_t max_avoid_end = 0;
    for (const VmRange& r : avoid) {
        if (r.base + r.size > max_avoid_end)
            max_avoid_end = r.base + r.size;
    }
    const size_t over = size + kVmGranularity;
    void* map_hint = nullptr;
    for (int attempt = 0; attempt < 4; ++attempt) {
        void* raw = ::mmap(map_hint, over, prot, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw == MAP_FAILED)
            return nullptr;
        const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw);
        const uintptr_t aligned = (raw_addr + kVmGranularity - 1ULL) & ~(kVmGranularity - 1ULL);
        const size_t lead = aligned - raw_addr;
        const size_t trail = (raw_addr + over) - (aligned + size);
        if (overlaps_any(aligned, size, avoid)) {
            ::munmap(raw, over);
            map_hint = reinterpret_cast<void*>(max_avoid_end + 0x10000000ULL * (attempt + 1));
            continue;
        }
        if (lead > 0)
            ::munmap(raw, lead);
        if (trail > 0)
            ::munmap(reinterpret_cast<void*>(aligned + size), trail);
        return reinterpret_cast<void*>(aligned);
    }
    return nullptr;
}

bool commit_private(void* addr, size_t size, Access access) {
    if (::mprotect(addr, size, prot_of(access)) == 0)
        return true;
    vm_os::fail(VmResult::refused);
    return false;
}

bool decommit_private(void* addr, size_t size) {
    ::madvise(addr, size, MADV_DONTNEED);
    return ::mprotect(addr, size, PROT_NONE) == 0;
}

void free_private(void* base, size_t size) {
    if (base)
        ::munmap(base, size);
}

void* alloc_private_at(uint64_t at, size_t bytes, Access access) {
    void* p = ::mmap(reinterpret_cast<void*>(at), bytes, prot_of(access),
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    return p == MAP_FAILED ? nullptr : p;
}

bool allocate_code_data_block(size_t min_code_bytes, size_t min_data_bytes, CodeDataBlock& out) {
    out = CodeDataBlock{};
    const size_t code = (min_code_bytes + kVmPage - 1) & ~size_t{kVmPage - 1};
    const size_t data = (min_data_bytes + kVmPage - 1) & ~size_t{kVmPage - 1};
    void* p = ::mmap(nullptr, code + data, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED)
        return false;
    const int fd = ::memfd_create("runlog-thunks", MFD_CLOEXEC);
    if (fd < 0 || ::ftruncate(fd, static_cast<off_t>(code)) != 0) {
        if (fd >= 0)
            ::close(fd);
        ::munmap(p, code + data);
        return false;
    }
    void* exec_v = ::mmap(p, code, PROT_READ | PROT_EXEC, MAP_SHARED | MAP_FIXED, fd, 0);
    void* data_v = ::mmap(static_cast<uint8_t*>(p) + code, data, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    void* write_v = ::mmap(nullptr, code, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    if (exec_v == MAP_FAILED || data_v == MAP_FAILED || write_v == MAP_FAILED) {
        if (write_v != MAP_FAILED)
            ::munmap(write_v, code);
        ::munmap(p, code + data);
        return false;
    }
    out.code_exec = static_cast<uint8_t*>(p);
    out.code_write = static_cast<uint8_t*>(write_v);
    out.code_size = code;
    out.data = static_cast<uint8_t*>(p) + code;
    out.data_size = data;
    return true;
}

} // namespace host::os
