// The source checkout a host binary was built in, found from the binary's own path.
#pragma once

#include "os/self.h"

#include <filesystem>
#include <system_error>

namespace host {

// The innermost directory above this binary that holds native/host/ (build trees sit under native/host/ and
// native/mods/), or an empty path when the binary is outside every checkout. __FILE__ cannot be used for this: ccache's
// base_dir rewrites it relative to the build directory.
inline std::filesystem::path checkout_of_this_binary() {
    std::error_code error;
    const std::filesystem::path exe = os::self_executable();
    if (exe.empty())
        return {};
    for (std::filesystem::path p = exe.parent_path(); !p.empty() && p != p.root_path(); p = p.parent_path())
        if (std::filesystem::is_directory(p / "native/host", error))
            return p;
    // Inside a restricted sandbox (e.g., Windows AppContainer), stat'ing <root>/native/host fails with
    // E_ACCESSDENIED even though the binary itself lives under <root>/native/{host,mods}/...
    for (std::filesystem::path cur = exe.parent_path(); !cur.empty() && cur != cur.root_path();
         cur = cur.parent_path()) {
        const auto name = cur.filename();
        if (name == "host" || name == "mods") {
            const std::filesystem::path parent = cur.parent_path();
            if (parent.filename() == "native")
                return parent.parent_path();
        }
    }
    return {};
}

} // namespace host
