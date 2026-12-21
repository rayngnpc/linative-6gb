#pragma once

// Fixes to single programs' machine code: DATA ONLY, deliberately outside HOST_TRANSLATOR_DIGEST's inputs
// (CMakeLists.txt). The matcher that applies them (translator/src/container.cpp, inside the digest) changes a program
// only when a record names it: `program` is its runtime hash (hash_shader_bytes over the whole container, the
// ShaderProgramRef::hash_fnv1a the pipeline keys use) and the trimmed code's length, FNV-1a 64 and the `from` words
// must all agree. So a program's translation depends on this table only through its own records, and
// identity(program) folds exactly those into that program's pipeline store keys (d3d12_pipelines_keys.cpp): editing
// the table retranslates only the programs it names (Prepare stays warm for everything else), while a program whose
// records went away keys as it did without them.
//
// Editing rules: only records here, nothing that changes how a record is matched or applied (that belongs in
// container.cpp, where it moves the digest). Several containers with the same code need one record each: vkx_census
// prints a "code patch candidate" line for every container whose code matches a record, named or not. The table's digest goes into
// the translator fingerprint (the launcher's Prepare check) and the learned write facts' identity.

#include <cstddef>
#include <cstdint>
#include <span>

namespace vkx_code_patches {

struct Record {
    uint64_t program = 0; // the runtime program hash it applies to
    size_t len = 0;       // trimmed code length in bytes (Fssm::code: code offset + 0x28, s_code_end filler trimmed)
    uint64_t fnv = 0;     // FNV-1a 64 of that code before the fix
    uint32_t at = 0;      // byte offset of the first word to change
    std::span<const uint32_t> from, to;
};

// CS_CalcChunkOffsets (meshlet_tessellation): the mesh dispatch record it writes. A console mesh dispatch has one
// dimension and its mesh programs read the group's x alone, so the title stores the record of the tessellated
// terrain's draws as (x, 0, 0) (v[4:7] at 0x234). Vulkan runs x * y * z groups, which makes every one of those draws
// empty: black ground and square holes. The two moves of 0 into v5 and v6 become moves of 1, so the record reads
// (x, 1, 1); nothing reads v5 or v6 between them and the store. larp has the same fix (by_hash/code.rs, at 0x1c4
// there: it counts from the code offset + 0x10). From linux-native pull request 28.
inline constexpr uint32_t kMeshRecordFrom[] = {0x7e0a0280u, 0x7e0c0280u}; // v_mov_b32 v5, 0; v_mov_b32 v6, 0
inline constexpr uint32_t kMeshRecordTo[] = {0x7e0a0281u, 0x7e0c0281u};   // v_mov_b32 v5, 1; v_mov_b32 v6, 1

inline constexpr Record kRecords[] = {
    {0x5643409033317777ull, 576, 0x1e4a453c1832b1afull, 0x1ac, kMeshRecordFrom, kMeshRecordTo},
};

inline constexpr std::span<const Record> records() noexcept { return kRecords; }

namespace detail {
constexpr uint64_t mix(uint64_t h, uint64_t v) noexcept {
    uint64_t z = h ^ (v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2));
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
constexpr uint64_t record_digest(const Record& r) noexcept {
    uint64_t h = mix(mix(mix(mix(0x434f444550415431ull, r.program), r.len), r.fnv), r.at);
    h = mix(h, r.from.size());
    for (uint32_t w : r.from)
        h = mix(h, w);
    h = mix(h, r.to.size());
    for (uint32_t w : r.to)
        h = mix(h, w);
    return h;
}
} // namespace detail

// What `program`'s translation takes from `table`: 0 when no record names it (its keys stay as they were without
// any), else a nonzero digest of its records in table order (the order they are tried in).
constexpr uint64_t identity(uint64_t program, std::span<const Record> table = kRecords) noexcept {
    uint64_t h = 0;
    for (const Record& r : table)
        if (r.program == program)
            h = detail::mix(h ? h : 0x5052474d50415431ull, detail::record_digest(r));
    return h;  // a named program's digest is 0 with odds of 2^-64; keys treat 0 as "no record"
}

// The whole table, for the translator fingerprint and the write facts' identity: 0 when empty.
constexpr uint64_t table_digest(std::span<const Record> table = kRecords) noexcept {
    uint64_t h = 0;
    for (const Record& r : table)
        h = detail::mix(h ? h : 0x5441424c45504131ull, detail::record_digest(r));
    return h;
}

} // namespace vkx_code_patches
