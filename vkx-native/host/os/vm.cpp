// The parts of os/vm.h that are the same on every OS: the table of claimed windows, the argument checks every window
// operation makes, and the launcher's hand-off (kWindowsEnvVar).
#include "os/env.h"
#include "os/vm_internal.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace host::os {

namespace {

// Few windows, claimed once each at start-up and read on every window operation: a fixed table whose entries are
// published by their size (0: empty).
struct Window {
    std::atomic<uint64_t> base{0};
    std::atomic<uint64_t> size{0};
};
constexpr size_t kMaxWindows = 16;
std::array<Window, kMaxWindows> g_windows;
std::mutex g_claim_mu;

// The launcher's list, read (and removed from the environment) at the first claim.
bool g_env_read = false;
std::vector<VmRange> g_named;

bool aligned(uint64_t v, uint64_t unit) {
    return (v & (unit - 1)) == 0;
}

// The checks every operation on part of a window makes.
VmResult check_range(uint64_t addr, uint64_t bytes) {
    if (bytes == 0 || !aligned(addr, kVmGranularity) || !aligned(bytes, kVmGranularity) || addr + bytes < addr)
        return VmResult::misaligned;
    for (const Window& w : g_windows) {
        const uint64_t size = w.size.load(std::memory_order_acquire);
        const uint64_t base = w.base.load(std::memory_order_relaxed);
        if (size != 0 && addr >= base && addr - base < size)
            return bytes <= size - (addr - base) ? VmResult::ok : VmResult::not_window;
    }
    return VmResult::not_window;
}

thread_local int g_error = 0;

} // namespace

void vm_os::set_error(int error) {
    g_error = error;
}
int vm_error() {
    return g_error;
}

const char* to_string(VmResult r) {
    switch (r) {
    case VmResult::ok:
        return "ok";
    case VmResult::taken:
        return "taken";
    case VmResult::not_window:
        return "not_window";
    case VmResult::misaligned:
        return "misaligned";
    case VmResult::busy:
        return "busy";
    case VmResult::refused:
        return "refused";
    }
    return "?";
}

VmResult claim_window(uint64_t base, uint64_t size) {
    if (size == 0 || !aligned(base, kVmGranularity) || !aligned(size, kVmGranularity) || base + size < base)
        return VmResult::misaligned;
    std::lock_guard lk(g_claim_mu);
    if (!g_env_read) {
        g_env_read = true;
        if (const char* text = std::getenv(kWindowsEnvVar)) {
            parse_windows(text, g_named); // a malformed list names nothing: every window is reserved here instead
            unset_env(kWindowsEnvVar);
        }
    }
    Window* empty = nullptr;
    for (Window& w : g_windows) {
        const uint64_t wsize = w.size.load(std::memory_order_relaxed);
        const uint64_t wbase = w.base.load(std::memory_order_relaxed);
        if (wsize == 0) {
            empty = empty ? empty : &w;
            continue;
        }
        if (wbase == base && wsize == size)
            return VmResult::ok;
        if (base < wbase + wsize && wbase < base + size)
            return VmResult::taken; // overlaps another window of ours
    }
    if (!empty)
        return VmResult::refused;
    bool named = false;
    for (const VmRange& r : g_named)
        named = named || (r.base == base && r.size == size);
    if (const VmResult r = vm_os::reserve_window(base, size, named); r != VmResult::ok)
        return r;
    empty->base.store(base, std::memory_order_relaxed);
    empty->size.store(size, std::memory_order_release);
    return VmResult::ok;
}

VmResult release_window(uint64_t base) {
    std::lock_guard lk(g_claim_mu);
    for (Window& w : g_windows) {
        const uint64_t size = w.size.load(std::memory_order_relaxed);
        if (size == 0 || w.base.load(std::memory_order_relaxed) != base)
            continue;
        if (const VmResult r = vm_os::free_window(base, size); r != VmResult::ok)
            return r;
        w.size.store(0, std::memory_order_release);
        return VmResult::ok;
    }
    return VmResult::not_window;
}

VmResult commit(uint64_t addr, uint64_t bytes, Access access) {
    const VmResult r = check_range(addr, bytes);
    return r == VmResult::ok ? vm_os::commit(addr, bytes, access) : r;
}

VmResult map_view(uint64_t addr, uint64_t bytes, Fd section, uint64_t offset, Access access) {
    VmResult r = check_range(addr, bytes);
    if (r == VmResult::ok && !aligned(offset, kVmGranularity))
        r = VmResult::misaligned;
    return r == VmResult::ok ? vm_os::map_view(addr, bytes, section, offset, access) : r;
}

VmResult map_view_granules(uint64_t addr, uint64_t bytes, Fd section, uint64_t offset, Access access) {
    VmResult r = check_range(addr, bytes);
    if (r == VmResult::ok && !aligned(offset, kVmGranularity))
        r = VmResult::misaligned;
    return r == VmResult::ok ? vm_os::map_view_granules(addr, bytes, section, offset, access) : r;
}

VmResult release(uint64_t addr, uint64_t bytes) {
    const VmResult r = check_range(addr, bytes);
    return r == VmResult::ok ? vm_os::release(addr, bytes) : r;
}

VmResult protect(uint64_t addr, uint64_t bytes, Access access) {
    if (bytes == 0 || !aligned(addr, kVmPage) || !aligned(bytes, kVmPage) || addr + bytes < addr)
        return VmResult::misaligned;
    return vm_os::protect(addr, bytes, access);
}

bool overlaps_any(uint64_t start, uint64_t size, std::span<const VmRange> ranges) {
    const uint64_t end = start + size;
    if (end < start)
        return true;
    for (const VmRange& r : ranges) {
        if (start < r.base + r.size && r.base < end)
            return true;
    }
    return false;
}

std::string format_windows(std::span<const VmRange> windows) {
    std::string out;
    char buf[48];
    for (const VmRange& w : windows) {
        std::snprintf(buf, sizeof buf, "%s0x%" PRIx64 "+0x%" PRIx64, out.empty() ? "" : ",", w.base, w.size);
        out += buf;
    }
    return out;
}

bool parse_windows(std::string_view text, std::vector<VmRange>& out) {
    std::vector<VmRange> got;
    // One "0x<hex>" number at the front of `s`, consumed.
    auto number = [](std::string_view& s, uint64_t& v) {
        if (s.size() < 3 || s[0] != '0' || (s[1] != 'x' && s[1] != 'X'))
            return false;
        size_t i = 2;
        v = 0;
        for (; i < s.size() && i < 18; ++i) {
            const char c = s[i];
            const int d = c >= '0' && c <= '9'   ? c - '0'
                          : c >= 'a' && c <= 'f' ? c - 'a' + 10
                          : c >= 'A' && c <= 'F' ? c - 'A' + 10
                                                 : -1;
            if (d < 0)
                break;
            v = v << 4 | static_cast<uint64_t>(d);
        }
        if (i == 2 || (i < s.size() && std::isxdigit(static_cast<unsigned char>(s[i]))))
            return false; // no digits, or more than 16
        s.remove_prefix(i);
        return true;
    };
    while (!text.empty()) {
        VmRange r;
        if (!number(text, r.base) || text.empty() || text[0] != '+')
            return false;
        text.remove_prefix(1);
        if (!number(text, r.size) || r.size == 0 || r.base + r.size < r.base)
            return false;
        got.push_back(r);
        if (!text.empty()) {
            if (text[0] != ',' || text.size() == 1)
                return false;
            text.remove_prefix(1);
        }
    }
    out = std::move(got);
    return true;
}

namespace vm_os {

namespace {
std::string format_size_short(uint64_t bytes) {
    char buf[32];
    if (bytes >= (uint64_t{1} << 20))
        std::snprintf(buf, sizeof buf, "%" PRIu64 "MiB", (bytes + (uint64_t{1} << 19)) >> 20);
    else if (bytes >= 1024)
        std::snprintf(buf, sizeof buf, "%" PRIu64 "KiB", (bytes + uint64_t{511}) >> 10);
    else
        std::snprintf(buf, sizeof buf, "%" PRIu64 "B", bytes);
    return buf;
}
} // namespace

std::string format_va_occupants(std::vector<VaOccupant> items, uint64_t max_free, size_t max_entries) {
    if (items.empty())
        return "none";
    std::stable_sort(items.begin(), items.end(), [](const VaOccupant& a, const VaOccupant& b) {
        return a.bytes != b.bytes ? a.bytes > b.bytes : a.base < b.base;
    });
    const size_t limit = max_entries ? std::min(max_entries, items.size()) : items.size();
    std::string out;
    char buf[128];
    for (size_t i = 0; i < limit; ++i) {
        const VaOccupant& e = items[i];
        const std::string sz = format_size_short(e.bytes);
        const char* label = e.owner.empty() ? e.kind : e.owner.c_str();
        std::snprintf(buf, sizeof buf, "%s%s@0x%" PRIx64 "+%s(%s)", i ? ", " : "", label, e.base, sz.c_str(), e.kind);
        out += buf;
    }
    if (items.size() > limit) {
        std::snprintf(buf, sizeof buf, " (+%zu more)", items.size() - limit);
        out += buf;
    }
    out += " [max_free=" + format_size_short(max_free) + "]";
    return out;
}

} // namespace vm_os

} // namespace host::os
