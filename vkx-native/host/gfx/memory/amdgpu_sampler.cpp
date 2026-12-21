#include "gfx/memory/amdgpu_sampler.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__linux__)
#include <dirent.h>
#include <fcntl.h>
#include <limits.h>
#include <unistd.h>
#endif

namespace host::gfx::memory::amdgpu {

namespace {

constexpr uint64_t kInt64Max = uint64_t(INT64_MAX);

std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t'))
        s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n'))
        s.remove_suffix(1);
    return s;
}

std::optional<uint64_t> parse_uint(std::string_view s) {
    if (s.empty())
        return std::nullopt;
    uint64_t v = 0;
    for (char c : s) {
        if (c < '0' || c > '9')
            return std::nullopt;
        const uint64_t d = uint64_t(c - '0');
        if (v > (UINT64_MAX - d) / 10)
            return std::nullopt;
        v = v * 10 + d;
    }
    return v;
}

#if defined(__linux__)
// The whole of a small text file (fdinfo and sysfs files are a few KiB at most); false when it cannot be opened.
bool read_small(const std::string& path, std::string& out) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return false;
    out.clear();
    char buf[4096];
    for (;;) {
        const ssize_t n = ::read(fd, buf, sizeof buf);
        if (n < 0) {
            ::close(fd);
            return false;
        }
        if (n == 0)
            break;
        out.append(buf, size_t(n));
        if (out.size() > (64u << 10))
            break;
    }
    ::close(fd);
    return true;
}

bool read_u64(const std::string& path, uint64_t& out) {
    std::string text;
    if (!read_small(path, text))
        return false;
    const auto v = parse_uint(trim(text));
    if (!v)
        return false;
    out = *v;
    return true;
}
#endif

} // namespace

std::optional<uint64_t> parse_size(std::string_view value) {
    value = trim(value);
    size_t i = 0;
    while (i < value.size() && value[i] >= '0' && value[i] <= '9')
        ++i;
    const auto n = parse_uint(value.substr(0, i));
    if (!n)
        return std::nullopt;
    const std::string_view unit = trim(value.substr(i));
    unsigned shift = 0;
    if (unit.empty())
        shift = 0;
    else if (unit == "KiB")
        shift = 10;
    else if (unit == "MiB")
        shift = 20;
    else if (unit == "GiB")
        shift = 30;
    else
        return std::nullopt;
    if (shift && *n > (UINT64_MAX >> shift))
        return std::nullopt;
    return *n << shift;
}

Fdinfo parse_fdinfo(std::string_view text) {
    Fdinfo f;
    while (!text.empty()) {
        const size_t nl = text.find('\n');
        const std::string_view line = text.substr(0, nl);
        text = nl == std::string_view::npos ? std::string_view{} : text.substr(nl + 1);
        const size_t colon = line.find(':');
        if (colon == std::string_view::npos)
            continue;
        const std::string_view key = trim(line.substr(0, colon));
        const std::string_view val = trim(line.substr(colon + 1));
        if (key == "drm-driver")
            f.driver = std::string(val);
        else if (key == "drm-pdev")
            f.pdev = std::string(val);
        else if (key == "drm-client-id")
            f.client_id = parse_uint(val);
        else if (key == "drm-total-vram")
            f.total_vram = parse_size(val);
        else if (key == "drm-resident-vram")
            f.resident_vram = parse_size(val);
        else if (key == "drm-total-gtt")
            f.total_gtt = parse_size(val);
        else if (key == "drm-resident-gtt")
            f.resident_gtt = parse_size(val);
        else if (key == "amd-evicted-vram")
            f.evicted_vram = parse_size(val);
    }
    return f;
}

const char* evicted_from_name(EvictedFrom f) {
    switch (f) {
    case EvictedFrom::Field:
        return "field";
    case EvictedFrom::TotalResident:
        return "total_less_resident";
    case EvictedFrom::None:
        break;
    }
    return "none";
}

Evicted evicted_of(const Fdinfo& f) {
    if (f.evicted_vram && *f.evicted_vram <= kInt64Max && (!f.total_vram || *f.evicted_vram <= *f.total_vram))
        return {*f.evicted_vram, EvictedFrom::Field};
    if (f.total_vram && f.resident_vram)
        return {*f.total_vram > *f.resident_vram ? *f.total_vram - *f.resident_vram : 0, EvictedFrom::TotalResident};
    return {};
}

std::string pci_address(uint32_t domain, uint32_t bus, uint32_t device, uint32_t function) {
    char s[32];
    std::snprintf(s, sizeof s, "%04x:%02x:%02x.%x", domain, bus, device, function);
    return s;
}

uint64_t gtt_deficit(const Sample& s) noexcept {
    if (!s.valid || s.gtt_total == 0)
        return 0;
    const uint64_t reserve = s.gtt_total <= kGttSmallTotal ? kGttReserveSmall : kGttReserve;
    const uint64_t need = s.gtt_used + reserve;
    const uint64_t over_reserve = need > s.gtt_total ? need - s.gtt_total : 0;
    const uint64_t over_cap = s.gtt_used > kGttUsedCap ? s.gtt_used - kGttUsedCap : 0;
    return std::max(over_reserve, over_cap);
}

#if defined(__linux__)

bool Sampler::open(std::string_view pdev, Paths paths) {
    std::lock_guard lk(mu_);
    paths_ = std::move(paths);
    pdev_ = std::string(pdev);
    device_dir_.clear();
    DIR* d = ::opendir(paths_.sys_drm.c_str());
    if (!d)
        return false;
    std::vector<std::string> names;
    while (const dirent* e = ::readdir(d)) {
        // card<N> only: the connectors (card1-DP-1) and render nodes share the same device directory.
        const char* n = e->d_name;
        if (std::strncmp(n, "card", 4) != 0 || !parse_uint(n + 4))
            continue;
        names.emplace_back(n);
    }
    ::closedir(d);
    std::sort(names.begin(), names.end());
    for (const std::string& n : names) {
        const std::string link = paths_.sys_drm + "/" + n + "/device";
        char real[PATH_MAX];
        if (!::realpath(link.c_str(), real))
            continue;
        const char* base = std::strrchr(real, '/');
        base = base ? base + 1 : real;
        if (pdev_ != base)
            continue;
        uint64_t total = 0;
        if (!read_u64(link + "/mem_info_vram_total", total))
            continue;
        device_dir_ = link;
        return true;
    }
    return false;
}

bool Sampler::read_fdinfo_locked(int fd, Fdinfo& out) const {
    std::string text;
    if (!read_small(paths_.proc_fdinfo + "/" + std::to_string(fd), text))
        return false;
    out = parse_fdinfo(text);
    return out.driver == "amdgpu" && out.pdev == pdev_ && out.client_id.has_value();
}

void Sampler::full_scan_locked(uint64_t now_ns) {
    ++full_scans_;
    last_scan_ns_ = now_ns;
    scanned_ = true;
    rescan_now_ = false;
    kept_.clear();
    DIR* d = ::opendir(paths_.proc_fdinfo.c_str());
    if (!d)
        return;
    const int own = ::dirfd(d);
    while (const dirent* e = ::readdir(d)) {
        const auto n = parse_uint(e->d_name);
        if (!n || *n > uint64_t(INT_MAX) || int(*n) == own)
            continue;
        const int fd = int(*n);
        if (!paths_.proc_fd.empty()) {
            // Only DRM device files: a readlink is far cheaper than reading and parsing every fdinfo file.
            char target[64];
            const std::string link = paths_.proc_fd + "/" + e->d_name;
            const ssize_t k = ::readlink(link.c_str(), target, sizeof target - 1);
            if (k <= 0)
                continue;
            target[k] = 0;
            if (std::strncmp(target, "/dev/dri/", 9) != 0)
                continue;
        }
        Fdinfo f;
        if (!read_fdinfo_locked(fd, f))
            continue;
        kept_.push_back({fd, *f.client_id});
    }
    ::closedir(d);
    // One descriptor per client, the lowest: a dup() of the same file is the same client and would count it twice.
    std::sort(kept_.begin(), kept_.end(), [](const Kept& a, const Kept& b) { return a.fd < b.fd; });
    std::vector<Kept> unique;
    for (const Kept& k : kept_)
        if (std::none_of(unique.begin(), unique.end(), [&](const Kept& u) { return u.client_id == k.client_id; }))
            unique.push_back(k);
    kept_ = std::move(unique);
}

Sample Sampler::sample(uint64_t now_ns) {
    std::lock_guard lk(mu_);
    if (have_last_ && now_ns >= last_.t_ns && now_ns - last_.t_ns < kMinIntervalNs)
        return last_;
    ++reads_;
    Sample s;
    s.t_ns = now_ns;
    if (!device_dir_.empty()) {
        s.valid = read_u64(device_dir_ + "/mem_info_vram_used", s.vram_used) &&
                  read_u64(device_dir_ + "/mem_info_vram_total", s.vram_total) &&
                  read_u64(device_dir_ + "/mem_info_gtt_used", s.gtt_used) &&
                  read_u64(device_dir_ + "/mem_info_gtt_total", s.gtt_total);
    }
    if (s.valid) {
        const uint64_t rescan_after = kept_.empty() ? kRescanEmptyNs : kRescanNs;
        if (!scanned_ || rescan_now_ || now_ns < last_scan_ns_ || now_ns - last_scan_ns_ >= rescan_after)
            full_scan_locked(now_ns);
        // A kept descriptor that closed, or now names another file, sends a full scan at once: the sum must not
        // silently lose a client.
        for (int pass = 0; pass < 2; ++pass) {
            Sample sum = s;
            bool stale = false;
            for (const Kept& k : kept_) {
                Fdinfo f;
                if (!read_fdinfo_locked(k.fd, f) || *f.client_id != k.client_id) {
                    stale = true;
                    break;
                }
                ++sum.clients;
                sum.proc_total_vram += f.total_vram.value_or(0);
                sum.proc_resident_vram += f.resident_vram.value_or(0);
                sum.proc_resident_gtt += f.resident_gtt.value_or(0);
                const Evicted ev = evicted_of(f);
                sum.evicted += ev.bytes;
                if (uint8_t(ev.from) > uint8_t(sum.evicted_from))
                    sum.evicted_from = ev.from;
            }
            if (!stale) {
                s = sum;
                break;
            }
            if (pass == 0)
                full_scan_locked(now_ns);
            else
                rescan_now_ = true;
        }
    }
    last_ = s;
    have_last_ = true;
    return s;
}

#else // !__linux__

bool Sampler::open(std::string_view, Paths) {
    return false;
}
bool Sampler::read_fdinfo_locked(int, Fdinfo&) const {
    return false;
}
void Sampler::full_scan_locked(uint64_t) {}
Sample Sampler::sample(uint64_t now_ns) {
    Sample s;
    s.t_ns = now_ns;
    return s;
}

#endif

uint64_t Sampler::full_scans() const {
    std::lock_guard lk(mu_);
    return full_scans_;
}
uint64_t Sampler::reads() const {
    std::lock_guard lk(mu_);
    return reads_;
}
std::vector<int> Sampler::kept_fds() const {
    std::lock_guard lk(mu_);
    std::vector<int> out;
    for (const Kept& k : kept_)
        out.push_back(k.fd);
    return out;
}

} // namespace host::gfx::memory::amdgpu
