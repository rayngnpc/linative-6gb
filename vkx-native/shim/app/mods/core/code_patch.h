#pragma once
// vkx's stand-in for the part of the shared port's binary-patching library (host/patch/code_patch.h) its handlers
// call themselves (player_hooks: finding and decoding addresses in the executable's sections). Implemented in
// abi/vkx_hooks.cpp on vkx's port of their binder; the rule reading and session code stay theirs alone.
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mods {

struct ImageSection {
    std::string name;
    uint32_t rva = 0;
    const uint8_t* bytes = nullptr;
    size_t len = 0;
};

struct ImageMatch {
    uint32_t rva = 0;
    const uint8_t* bytes = nullptr;
    size_t left = 0;
};

// The one place `pattern` (bytes, -1 for any) occurs in `section`. False, saying why, for none or several.
bool find_unique(const std::vector<ImageSection>& image, const std::string& section, const std::vector<int>& pattern,
                 ImageMatch& out, std::string* err);

// What the instruction at `insn` (at `rva`, `avail` bytes readable) reaches: a relative call/jmp/jcc target or a
// rip-relative operand's address.
bool decode_target(const uint8_t* insn, size_t avail, uint32_t rva, uint32_t& target, std::string* err);

} // namespace mods
