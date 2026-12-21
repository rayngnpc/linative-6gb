#pragma once

// What the amdgpu kernel driver says about this process's video memory and the card's, for Radeon cards on Linux.
// VK_EXT_memory_budget on RADV reports what the process allocated, not what stays on the card, so it cannot show a
// page-out; the kernel can. Two sources:
//  - the process's DRM file descriptors, /proc/self/fdinfo/<fd> (the kernel's Documentation/gpu/drm-usage-stats.rst):
//    `drm-total-vram` (buffers that belong in VRAM), `drm-resident-vram` (those in VRAM now) and amdgpu's own
//    `amd-evicted-vram` (those that belong in VRAM and are elsewhere);
//  - the card's sysfs files, mem_info_vram_used/total and mem_info_gtt_used/total (bytes, every process).
// Finding the DRM descriptors means reading every fdinfo file of the process, slow with thousands of descriptors, so
// the sampler does it rarely and keeps the ones it found, rereading only those.

#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace host::gfx::memory::amdgpu {

// "<uint>" (bytes), "<uint> KiB", "<uint> MiB" or "<uint> GiB", surrounding blanks allowed. Null for anything else or
// a value whose bytes do not fit in 64 bits.
std::optional<uint64_t> parse_size(std::string_view value);

// One DRM client as one fdinfo file describes it. Sizes in bytes; absent fields stay null.
struct Fdinfo {
    std::string driver; // drm-driver; empty: not a DRM file
    std::string pdev;   // drm-pdev, "0000:05:00.0"
    std::optional<uint64_t> client_id;
    std::optional<uint64_t> total_vram, resident_vram, total_gtt, resident_gtt;
    std::optional<uint64_t> evicted_vram; // amd-evicted-vram as printed (may be wrapped: see evicted_of)
};
Fdinfo parse_fdinfo(std::string_view text);

enum class EvictedFrom : uint8_t {
    None,          // neither source available
    Field,         // amd-evicted-vram
    TotalResident, // drm-total-vram less drm-resident-vram
};
const char* evicted_from_name(EvictedFrom);
struct Evicted {
    uint64_t bytes = 0;
    EvictedFrom from = EvictedFrom::None;
};
// The client's VRAM buffers held elsewhere. amd-evicted-vram unless it is missing, or above INT64_MAX (amdgpu on
// kernel 7.3 keeps the count signed and prints it unsigned, so a count driven below zero prints near 2^64), or above
// drm-total-vram (it counts a subset of those buffers); then drm-total-vram less drm-resident-vram, floored at 0.
Evicted evicted_of(const Fdinfo&);

// "dddd:bb:dd.f", the form drm-pdev and the sysfs PCI device directories use.
std::string pci_address(uint32_t domain, uint32_t bus, uint32_t device, uint32_t function);

struct Sample {
    bool valid = false;     // the card's sysfs files were read
    uint64_t t_ns = 0;      // when it was taken (the caller's clock)
    uint64_t vram_used = 0; // sysfs, every process
    uint64_t vram_total = 0;
    uint64_t gtt_used = 0;
    uint64_t gtt_total = 0;
    uint32_t clients = 0; // distinct DRM clients of this process on the card
    uint64_t proc_total_vram = 0, proc_resident_vram = 0, proc_resident_gtt = 0; // fdinfo, summed over clients
    uint64_t evicted = 0;                         // fdinfo, summed over clients (evicted_of)
    EvictedFrom evicted_from = EvictedFrom::None; // the weakest source among the clients summed
};

// GTT kept free: 3,072 MiB, or 4,096 MiB on GTT of 16 GiB or less; past 12,288 MiB used GTT counts as short anyway.
// A command submission fails when an evicted buffer cannot be validated back, and evicted VRAM lands in GTT.
inline constexpr uint64_t kGttReserve = 3072ull << 20;
inline constexpr uint64_t kGttReserveSmall = 4096ull << 20;
inline constexpr uint64_t kGttSmallTotal = 16ull << 30;
inline constexpr uint64_t kGttUsedCap = 12288ull << 20;
// How far GTT use is past those limits (0: fine, or no sample).
uint64_t gtt_deficit(const Sample&) noexcept;

class Sampler {
  public:
    static constexpr uint64_t kMinIntervalNs = 250'000'000ull;   // a sample at most this often
    static constexpr uint64_t kRescanNs = 30'000'000'000ull;     // full fdinfo scan with descriptors kept
    static constexpr uint64_t kRescanEmptyNs = 2'000'000'000ull; // full fdinfo scan while none is kept
    struct Paths {
        std::string sys_drm = "/sys/class/drm"; // card*/device -> the PCI device directory
        std::string proc_fdinfo = "/proc/self/fdinfo";
        std::string proc_fd = "/proc/self/fd"; // empty: no /dev/dri prefilter (fixtures)
    };

    // Finds the card at `pdev` among sys_drm/card*/device (by the PCI directory's name) with the amdgpu mem_info files.
    bool open(std::string_view pdev, Paths paths);
    bool open(std::string_view pdev) { return open(pdev, Paths{}); }
    const std::string& device_dir() const noexcept { return device_dir_; }
    const std::string& pdev() const noexcept { return pdev_; }

    // A fresh sample when the last is kMinIntervalNs old or older, else the last one. Thread-safe.
    Sample sample(uint64_t now_ns);

    uint64_t full_scans() const; // tests
    uint64_t reads() const;      // tests: samples actually taken
    std::vector<int> kept_fds() const;

  private:
    struct Kept {
        int fd = -1;
        uint64_t client_id = 0;
    };
    void full_scan_locked(uint64_t now_ns);
    bool read_fdinfo_locked(int fd, Fdinfo& out) const;

    mutable std::mutex mu_;
    Paths paths_;
    std::string device_dir_, pdev_;
    std::vector<Kept> kept_;
    uint64_t last_scan_ns_ = 0;
    bool scanned_ = false;
    bool rescan_now_ = false;
    Sample last_{};
    bool have_last_ = false;
    uint64_t full_scans_ = 0, reads_ = 0;
};

} // namespace host::gfx::memory::amdgpu
