// vkx's stand-in for the shared port's mods/core/code_patch.h in their handler tests (tools/port_handler_tests.py):
// where a test checked that a rule file reads cleanly, it checks that vkx carries the rule (rules.inc).
#pragma once

#include <cstdio>
#include <string>
#include <string_view>

extern "C" int vkx_hooks_test_rule_known(const char* name);

namespace vkx_test {

// "stream.sw_decode_multi.toml" or "stream.sw_decode_multi": whether rules.inc holds that rule.
inline bool rule_known(std::string_view rel_path) {
    std::string name(rel_path.substr(rel_path.find_last_of('/') + 1));
    if (name.size() > 5 && name.ends_with(".toml"))
        name.resize(name.size() - 5);
    return vkx_hooks_test_rule_known(name.c_str()) == 1;
}

// A check of theirs left out of the port, said so in the output.
inline void skipped(const char* name, const char* why) {
    std::printf("SKIP  %-46s (%s)\n", name, why);
    std::fflush(stdout);
}

} // namespace vkx_test
