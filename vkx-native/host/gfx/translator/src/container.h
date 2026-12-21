// The containers a GPU program arrives in: a DXBC container (as the device receives it at pipeline creation), its
// parts, and the console's FSSM payloads inside its DXIL part (XDAT directory, tag 0x0d, XBCH header, zlib).
// Layout read by the shader area (native/shader/README.md, "Containers"); every field here is checked over the
// whole corpus by the offline tool's scan.
#pragma once

#include "../../code_patches/code_patch_table.h" // data only, outside the digest (CMakeLists.txt)

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace xlat {

enum class FssmStage : uint8_t { es = 2, gs = 3, vs = 4, ps = 5, cs = 6, ms = 7 };

struct Part {
    uint32_t tag = 0; // four letters, little-endian ('PRIV' = 0x56495250)
    std::span<const uint8_t> bytes;
};

constexpr uint32_t fourcc(const char (&s)[5]) {
    return uint32_t(uint8_t(s[0])) | uint32_t(uint8_t(s[1])) << 8 | uint32_t(uint8_t(s[2])) << 16 |
           uint32_t(uint8_t(s[3])) << 24;
}

struct Fssm {
    std::span<const uint8_t> blob; // the whole inflated payload
    std::span<const uint8_t> code; // machine code: from code offset + 0x28, s_code_end filler trimmed
    uint32_t code_end_words = 0;   // the s_code_end filler trimmed: 28 to 43 words in every game payload
    uint8_t stage_byte = 0;        // 0x100
    uint8_t wave = 64;             // 32 when bit 5 of the byte at 0xd4 is set
    uint32_t mode = 0;             // 0x104: the initial MODE register
    uint32_t lds_bytes = 0;        // 0x10c
};

struct Container {
    std::span<const uint8_t> dxbc;
    std::vector<Part> parts;
    uint32_t dxil_version = 0;                  // the DXIL part's first word; stage in bits 31:16
    std::vector<std::vector<uint8_t>> inflated; // the FSSM payloads, in directory order
    std::vector<Fssm> fssm;
    uint32_t patch_candidates = 0; // payloads whose code matches a code patch record, named by it or not
    uint32_t patches_applied = 0;  // of those, the ones patched (their container is the record's program)

    std::span<const uint8_t> part(uint32_t tag) const {
        for (const Part& p : parts)
            if (p.tag == tag)
                return p.bytes;
        return {};
    }
};

// Parses a DXBC container and inflates its FSSM payloads. Returns false with `why` set when anything does not parse.
bool parse_container(std::span<const uint8_t> dxbc, Container& out, std::string& why);

// Per-PC descriptor load annotation from FSSM XBSC_Passthrough type 7 (XBSC_Passthrough_CombinedDescriptorLoadInfo).
struct FssmDescLoad {
    uint32_t pc = 0;         // code byte offset (inst_offset_in_bytes - 0x18)
    uint8_t res_class = 255; // DXIL ResourceClass: 0=SRV, 1=UAV, 2=CBV, 3=SAMPLER
    uint8_t res_kind = 0;    // PSVResourceKind (Texture2D, StructuredBuffer, ...)
    bool dynamic = false;    // kind == 2 (Dynamic heap index)
    bool is_rov = false;     // flags bit 0
};

// Static resource summary decoded from an FSSM payload's XBSC_UsedResourceInfo & CombinedDescriptorLoadInfo tables.
struct FssmResources {
    bool has_used_resources = false;
    bool has_any_uav = false;
    std::vector<FssmDescLoad> desc_loads; // sorted by pc
};

// Decodes FSSM XBSC_UsedResourceInfo and CombinedDescriptorLoadInfo (type 7) from an inflated FSSM blob.
// Safe on any blob: returns false and leaves `out` empty if the blob lacks the tables or fails bounds checks.
bool parse_fssm_resources(std::span<const uint8_t> fssm_blob, FssmResources& out);

// A fix to one program's machine code (code_patches/code_patch_table.h, data outside the digest), applied as
// parse_container() inflates it: the record names the program by its runtime hash, and its trimmed code
// (Fssm::code: from the code offset + 0x28, s_code_end filler trimmed) must have the record's length and FNV-1a 64,
// and read `from` at `at`, before those words become `to`.
using CodePatch = vkx_code_patches::Record;

// The fixes parse_container() applies.
std::span<const CodePatch> code_patches();

// A container's runtime program hash (hash_shader_bytes: FNV-1a 64 of its bytes, then its length).
uint64_t program_hash(std::span<const uint8_t> container);

// Applies `p` to the code of `program` when it is the program and the code it names. Returns whether it changed.
bool apply_code_patch(std::span<uint8_t> code, const CodePatch& p, uint64_t program);

// The size a DXBC container states in its header (bytes 24..27), or 0 when the bytes are not one.
uint32_t dxbc_size(std::span<const uint8_t> bytes);

} // namespace xlat
