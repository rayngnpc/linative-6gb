// The game's shipped pipeline list, read from shaders.rpf: every unique compute, vertex, mesh and pixel program the
// console's boot prebuild captured (areas/graphics/q42-pipeline-cache.md), as the standalone programs the game hands
// device slots 62 and 86, so the prebuild can fill the pipeline store before the game starts (shipped_fill.h).
#pragma once

#include "os/file.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace host::app {

// One file inside the archive: where its stored bytes start, how many there are, and its size once read.
struct ArchiveEntry {
    uint64_t offset = 0, stored = 0, size = 0;
};
// shaders.rpf's three files (`native/x pkg find --archive shaders.rpf`, read): #0 the pipeline cache
// (platform:/shaders/v2.d3d12PipelineCache, 64 KiB zlib chunks, each padded to 16 bytes), #1 the `_init` shader group
// and #2 the main one (SGD5, stored).
struct ShippedArchive {
    ArchiveEntry cache, init_group, main_group;
};
ShippedArchive package_shaders_archive();

// Rasterisation flags a pre-rasterisation library depends on besides its program (areas/design/pipeline-miss.md 3.1),
// other than the defaults (solid, depth clip on, no conservative rasterisation): bits of a raster flag set.
enum RasterFlags : uint8_t { raster_no_depth_clip = 1, raster_conservative = 2 };
// The flag set a cache record's raster key (+0x28, the game's own hash of its rasteriser state; 18 distinct) stands
// for: 0 for the defaults and for keys not known to differ from them.
uint8_t raster_flags_of_key(uint64_t raster_key);

enum class StageKind : uint8_t { compute, vertex, mesh, pixel };
const char* stage_kind_name(StageKind k);

// A program of the list: an SGD5 record of one of the two shader groups, as the game creates programs from it
// (gfxProgram_CreateFromStream 0x14247f590: u8 name length, name, u8 kind, u32 n, n bytes, u64 key, 0x90 bytes,
// u32 m, m bytes; the n bytes are u32 0x000ddce7, u32 n, u32 size and raw deflate giving the DXBC container).
struct ShippedStage {
    StageKind kind = StageKind::compute;
    std::string name;
    uint64_t record = 0;            // the record's offset in shaders.rpf
    uint64_t deflate = 0;           // its deflate stream's offset in shaders.rpf
    uint32_t stored = 0;            // the deflate stream's bytes
    uint32_t size = 0;              // the container's bytes
    uint64_t key = 0;               // the u64 after the program bytes (the game's program+0x18)
    uint64_t hash = 0;              // the container's hash as the graphics layer keys the program (ShaderProgramRef)
    uint8_t digest[16] = {};        // the container's HASH part: what the cache's stage blobs end in
    std::vector<uint32_t> partners; // pixel: the vertex or mesh stages it is paired with in the cache, by count
    std::vector<uint8_t> raster;    // vertex, mesh: the other raster flag sets the cache uses it under (RasterFlags)
    // Cached OSG1 target summary captured while `read_shipped_list` already has the container inflated, so warm
    // offline pixel checks know `can_dual_src` and guessed RT formats without re-inflating DXBC.
    bool ps_osg_known = false;
    bool ps_can_dual_src = false;
    uint32_t ps_default_num_rts = 0;
    uint32_t ps_default_rt_formats[8] = {};
};

struct ShippedList {
    std::string bad; // why the list could not be read; empty when read
    // The cache's own counts (header +0x50) and what its records name.
    uint32_t graphics = 0, compute = 0;
    uint32_t records_by_set[5] = {};  // ps+vs, ps+ms, ms, vs, any other (slots 3-6: ES/HS/LS/FS)
    uint32_t digests[4] = {};         // distinct stage digests named, by StageKind
    uint32_t orphans[4] = {};         // of them, digests no program record carries, by StageKind
    uint32_t slot6 = 0;               // records naming slot 6 (FS: driver-synthesized vertex fetch shader, no blob)
    uint32_t unhandled_slots[4] = {}; // records with shader stage in slots 3..5 (ES/HS/LS) or a stage blob in slot 6
    uint32_t records_scanned = 0;     // SGD5 program records in the two groups
    uint64_t content_key = 0;         // the cache header's (+0x48): ties the list to this package's shader groups
    std::vector<ShippedStage> stages; // compute first, then vertex, mesh and pixel; each by first use in the cache
};

// Reads the list from `rpf` (the package's shaders.rpf, or a test's archive of the same format).
ShippedList read_shipped_list(const std::filesystem::path& rpf, const ShippedArchive& at);

// The cache header's content key (+0x48) from the entry's first chunk alone (one 64 KiB read): what ties a record of
// the list to this package's shader groups, without reading the list; 0 when it does not read.
uint64_t shipped_content_key(const std::filesystem::path& rpf, const ArchiveEntry& cache);

// The container of one stage, inflated from the archive; empty when it does not inflate to what the list read.
std::vector<uint8_t> shipped_container(const std::filesystem::path& rpf, const ShippedStage& s);
// Same, reusing an already-open read-only descriptor (thread-safe via os::read_at; avoids tens of thousands of opens).
std::vector<uint8_t> shipped_container(os::Fd rpf_fd, const ShippedStage& s);

// A signature element of a container's ISG1 or OSG1 part (system values included, with their number).
struct SignatureElement {
    std::string semantic;
    uint32_t index = 0, system_value = 0, component_type = 0, reg = 0, mask = 0;
};
bool container_signature(const std::vector<uint8_t>& container, const char part[4], std::vector<SignatureElement>& out);

// One SGD5 record's container, inflated and checked: raw deflate of `stored` bytes giving a DXBC container of `size`.
std::string inflate_container(const uint8_t* deflate, uint32_t stored, uint32_t size, std::vector<uint8_t>& out);

} // namespace host::app
