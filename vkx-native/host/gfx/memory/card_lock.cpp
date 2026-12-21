#include "gfx/memory/card_lock.h"
#include "diag/diag.h"
#include "os/checkout.h"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <utility>

namespace host::gfx::memory {

namespace {
std::mutex g_path_mu;
std::string g_path; // set_card_lock_path; empty: not configured
bool g_off = false;  // set_card_lock_off: no lock at all, whatever the environment or the checkout says
} // namespace

void set_card_lock_off() {
    std::lock_guard lk(g_path_mu);
    g_off = true;
}

void set_card_lock_path(std::string path) {
    std::lock_guard lk(g_path_mu);
    g_path = std::move(path);
}

os::Fd open_card_lock(VkPhysicalDevice device) {
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(device, &p);
    if (p.vendorID != 0x1002)
        return os::kNoFd;
    std::string path;
    {
        std::lock_guard lk(g_path_mu);
        if (g_off && g_path.empty())
            return os::kNoFd;
        path = g_path;
    }
    if (path.empty()) {
        if (const char* e = std::getenv("GFX_RADEON_PREBUILD_LOCK"); e && *e) {
            path = e;
        } else {
            const std::filesystem::path checkout = checkout_of_this_binary();
            if (checkout.empty())
                return os::kNoFd;
            path = (checkout / "local/native/radeon.lock").string();
        }
    }
    const os::Fd fd = os::open_read(path);
    if (fd == os::kNoFd) {
        char q[256];
        DIAG(gfx_card_lock, "why=open_failed path=%s", diag::quote(q, sizeof q, path.c_str()));
    }
    return fd;
}

} // namespace host::gfx::memory
