#pragma once

// The program a shader's fault record names, for diag events (prog= is a problem's signature across runs).
//
// Kept out of translation_provider.{h,cpp} and app/src/translation.{h,cpp}: those files are hashed into the
// translator's identity (app/cmake/write_build_stamp.cmake), and a change there makes every prebuild record cold.

#include <cctype>
#include <cstdint>
#include <string>

#include "gfx/translation_provider.h"

namespace host::gfx {

// The nonzero ID a translated program writes into its fault records: the program hash folded to 32 bits, as
// app/src/translation.cpp computes Input::program_id (0 means none).
inline uint32_t program_fault_id(uint64_t hash) {
    const uint32_t folded = uint32_t(hash ^ (hash >> 32));
    return folded ? folded : 1;
}

// remember_program_id for a pipeline's stage: a translation built without the optional shader guards states ID 0,
// but its shaders still write the folded hash on an address miss, so the fault is attributed by that.
inline void remember_fault_program(uint32_t id, uint64_t program_hash) {
    remember_program_id(id ? id : program_fault_id(program_hash), program_hash);
}

// "0x<hash>" (or "0x<a>|0x<b>" when one ID was given to several programs), or "unknown".
inline std::string program_hashes_for_id(uint32_t id) {
    const std::string named = program_for_id(id); // "program 0x<16 hex> [or 0x<16 hex>...] (id 0x<8 hex>)"
    std::string out;
    for (size_t at = named.find("0x"); at != std::string::npos; at = named.find("0x", at + 2)) {
        size_t n = 0;
        while (at + 2 + n < named.size() && std::isxdigit(static_cast<unsigned char>(named[at + 2 + n])))
            ++n;
        if (n != 16)
            continue; // the id itself has 8 digits
        if (!out.empty())
            out += '|';
        out += named.substr(at, 18);
    }
    return out.empty() ? "unknown" : out;
}

} // namespace host::gfx
