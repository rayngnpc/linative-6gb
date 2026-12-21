// Cross-platform helpers for os/thread.h (shared between Linux and Windows).
#include "os/thread.h"

#include <algorithm>
#include <cstdio>
#include <string>
#include <system_error>
#include <vector>

namespace host::os {
namespace {

bool read_sysfs_line(const std::filesystem::path& path, std::string& out) {
    const std::string ps = path.string();
    FILE* f = std::fopen(ps.c_str(), "r");
    if (!f) {
        return false;
    }
    char buf[512];
    const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
    const bool had_err = std::ferror(f) != 0;
    std::fclose(f);
    if (had_err || n == 0) {
        return false;
    }
    buf[n] = '\0';
    size_t start = 0;
    while (start < n && (buf[start] == ' ' || buf[start] == '\t' || buf[start] == '\r' || buf[start] == '\n')) {
        ++start;
    }
    size_t end = n;
    while (end > start &&
           (buf[end - 1] == ' ' || buf[end - 1] == '\t' || buf[end - 1] == '\r' || buf[end - 1] == '\n')) {
        --end;
    }
    out.assign(buf + start, end - start);
    return !out.empty();
}

bool parse_uint_range(const char* s, size_t len, uint64_t& out) {
    if (len == 0) {
        return false;
    }
    uint64_t v = 0;
    for (size_t i = 0; i < len; ++i) {
        const char c = s[i];
        if (c < '0' || c > '9') {
            return false;
        }
        const uint64_t d = static_cast<uint64_t>(c - '0');
        if (v > (UINT64_MAX - d) / 10ULL) {
            return false;
        }
        v = v * 10ULL + d;
    }
    out = v;
    return true;
}

uint64_t parse_cache_size_bytes(const std::string& raw) {
    if (raw.empty()) {
        return 0;
    }
    size_t digits_end = 0;
    while (digits_end < raw.size() && raw[digits_end] >= '0' && raw[digits_end] <= '9') {
        ++digits_end;
    }
    uint64_t count = 0;
    if (digits_end == 0 || !parse_uint_range(raw.data(), digits_end, count) || count == 0) {
        return 0;
    }
    std::string suffix = raw.substr(digits_end);
    for (char& c : suffix) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    uint64_t mult = 1;
    if (suffix.empty() || suffix == "b") {
        mult = 1;
    } else if (suffix == "k" || suffix == "kb" || suffix == "kib") {
        mult = 1024ULL;
    } else if (suffix == "m" || suffix == "mb" || suffix == "mib") {
        mult = 1024ULL * 1024ULL;
    } else if (suffix == "g" || suffix == "gb" || suffix == "gib") {
        mult = 1024ULL * 1024ULL * 1024ULL;
    } else {
        return 0;
    }
    if (count > UINT64_MAX / mult) {
        return 0;
    }
    return count * mult;
}

bool parse_cpu_list(const std::string& raw, CpuSet& out) {
    cpu_zero(out);
    if (raw.empty()) {
        return false;
    }
    size_t pos = 0;
    bool any = false;
    while (pos <= raw.size()) {
        const size_t comma = raw.find(',', pos);
        const size_t tok_end = (comma == std::string::npos) ? raw.size() : comma;
        size_t s = pos;
        size_t e = tok_end;
        while (s < e && (raw[s] == ' ' || raw[s] == '\t')) {
            ++s;
        }
        while (e > s && (raw[e - 1] == ' ' || raw[e - 1] == '\t')) {
            --e;
        }
        if (s >= e) {
            return false;
        }
        const size_t dash = raw.find('-', s);
        if (dash != std::string::npos && dash < e) {
            uint64_t lo = 0;
            uint64_t hi = 0;
            if (!parse_uint_range(raw.data() + s, dash - s, lo) ||
                !parse_uint_range(raw.data() + dash + 1, e - (dash + 1), hi) || lo > hi ||
                hi >= static_cast<uint64_t>(kCpuSetSize)) {
                return false;
            }
            for (uint64_t c = lo; c <= hi; ++c) {
                cpu_set(static_cast<int>(c), out);
            }
            any = true;
        } else {
            uint64_t c = 0;
            if (!parse_uint_range(raw.data() + s, e - s, c) || c >= static_cast<uint64_t>(kCpuSetSize)) {
                return false;
            }
            cpu_set(static_cast<int>(c), out);
            any = true;
        }
        if (comma == std::string::npos) {
            break;
        }
        pos = comma + 1;
    }
    return any;
}

bool find_l3_cache_dir(const std::filesystem::path& cpu_dir, std::filesystem::path& out_dir) {
    const std::filesystem::path cache_dir = cpu_dir / "cache";
    const std::filesystem::path idx3 = cache_dir / "index3";
    std::error_code ec;
    if (std::filesystem::is_regular_file(idx3 / "size", ec) &&
        std::filesystem::is_regular_file(idx3 / "shared_cpu_list", ec)) {
        std::string lvl;
        if (!read_sysfs_line(idx3 / "level", lvl) || lvl == "3") {
            out_dir = idx3;
            return true;
        }
    }
    for (const auto& entry : std::filesystem::directory_iterator(cache_dir, ec)) {
        if (ec) {
            break;
        }
        const std::string name = entry.path().filename().string();
        if (name.rfind("index", 0) != 0) {
            continue;
        }
        std::string lvl;
        if (read_sysfs_line(entry.path() / "level", lvl) && lvl == "3" &&
            std::filesystem::is_regular_file(entry.path() / "size", ec) &&
            std::filesystem::is_regular_file(entry.path() / "shared_cpu_list", ec)) {
            out_dir = entry.path();
            return true;
        }
    }
    return false;
}

} // namespace

std::vector<L3CacheDomain> detect_l3_cache_domains_sysfs(const std::filesystem::path& sysfs_cpu_root,
                                                         const CpuSet& allowed) {
    std::vector<L3CacheDomain> out;
    if (cpu_count(allowed) == 0) {
        return out;
    }
    std::error_code ec;
    if (!std::filesystem::is_directory(sysfs_cpu_root, ec)) {
        return out;
    }

    struct RawDomain {
        L3CacheDomain domain;
        bool conflict = false;
    };
    std::vector<RawDomain> domains;

    for (const auto& entry : std::filesystem::directory_iterator(sysfs_cpu_root, ec)) {
        if (ec) {
            break;
        }
        const std::string fname = entry.path().filename().string();
        if (fname.size() <= 3 || fname.rfind("cpu", 0) != 0) {
            continue;
        }
        uint64_t cpu_id = 0;
        if (!parse_uint_range(fname.data() + 3, fname.size() - 3, cpu_id) ||
            cpu_id >= static_cast<uint64_t>(kCpuSetSize)) {
            continue;
        }
        if (!cpu_isset(static_cast<int>(cpu_id), allowed)) {
            continue;
        }
        std::filesystem::path l3_dir;
        if (!find_l3_cache_dir(entry.path(), l3_dir)) {
            continue;
        }
        std::string size_str;
        std::string list_str;
        if (!read_sysfs_line(l3_dir / "size", size_str) || !read_sysfs_line(l3_dir / "shared_cpu_list", list_str)) {
            continue;
        }
        const uint64_t l3_bytes = parse_cache_size_bytes(size_str);
        CpuSet shared{};
        if (l3_bytes == 0 || !parse_cpu_list(list_str, shared)) {
            continue;
        }
        CpuSet masked{};
        cpu_and(masked, shared, allowed);
        if (cpu_count(masked) == 0 || !cpu_isset(static_cast<int>(cpu_id), masked)) {
            continue;
        }

        bool found = false;
        for (auto& d : domains) {
            if (cpu_equal(d.domain.cpus, masked)) {
                if (d.domain.size_bytes != l3_bytes) {
                    d.conflict = true;
                }
                found = true;
                break;
            }
        }
        if (!found) {
            RawDomain d;
            d.domain.size_bytes = l3_bytes;
            d.domain.cpus = masked;
            domains.push_back(d);
        }
    }

    for (const auto& d : domains) {
        if (!d.conflict) {
            out.push_back(d.domain);
        }
    }
    return out;
}

} // namespace host::os
