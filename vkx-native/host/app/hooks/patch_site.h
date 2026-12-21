#pragma once
// What a host function a named code patch jumps to learns once its jump is written (mods/core/code_patch.h): where
// the jump is, where the covered bytes end, and the game addresses the patch bound for it (`[[target]]`). A host
// function takes every game address it uses from here, never from a stock address, so a build where the code moved
// either binds it where it is or leaves the patch unbound.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace host::app {

struct PatchSite {
    struct Target {
        std::string name;
        uint64_t address = 0;
    };
    std::string_view patch;      // the patch's name
    uint64_t image_base = 0;     // the patched image's base in memory
    uint64_t preferred_base = 0; // the base its file asks for (what the toolkit's addresses use)
    uint64_t site = 0;           // the jump's address
    uint64_t resume = 0;         // the address after the bytes the patch covers there (the jump and the writes that
                                 // follow it without a gap), where a function that returns to the game goes back to
    std::vector<Target> targets; // the patch's bound targets, as addresses

    // The bound target `name`. False, saying so in `err`, when the patch binds none of that name (a session compiled
    // before the patch had it, or its build pack file and the host function disagree; the run is refused).
    bool target(std::string_view name, uint64_t& out, std::string& err) const {
        for (const Target& t : targets)
            if (t.name == name) {
                out = t.address;
                return true;
            }
        err = "code patch " + std::string(patch) + " binds no target " + std::string(name) +
              " (a session compiled before it had one: compile the session again)";
        return false;
    }
    // An address in the image as the toolkit names it (at the file's preferred base), for logs.
    uint64_t toolkit_address(uint64_t address) const { return address - image_base + preferred_base; }
};

} // namespace host::app
