#pragma once

// program_writes.txt (gate 61's learned write facts) starts with the identity of the translator that produced the
// SPIR-V the facts were read from. A different identity (a new translator, other translation options, another custom
// shader pack) or a file without the line (written before it existed) means the facts may no longer hold: a program the
// old SPIR-V never stored from could store now, and split geometry would treat it as store-free. Such a file is
// started again.

#include <cstring>
#include <string>

namespace host::gfx {

inline std::string program_write_header(const std::string& identity) {
    return "# translator " + identity + "\n";
}

// `line` as fgets read it (newline kept). No identity: never matches, so nothing is kept or written.
inline bool program_write_header_matches(const char* line, const std::string& identity) {
    return !identity.empty() && line && program_write_header(identity) == line;
}

} // namespace host::gfx
