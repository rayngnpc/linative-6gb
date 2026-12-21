// The shipped pipeline list (shipped.h). Read the way the game reads its files, checked against q42's counts by the
// prebuild's own output; nothing here depends on the executable.
//
// The cache (q42 section 1): header (u32 0x09005350, library name, build version, u64 content key at +0x48, then u32
// counts G, C, B, P, blob bytes, code bytes at +0x50), G graphics records of 0x70 bytes from +0x80, C compute records
// of 0x18, B blob {offset, size} pairs, P program pairs, the blob section and the code section. A graphics record's
// seven {program, stage blob} pairs at +0x38 match D3D12XBOX_DESERIALIZE_GRAPHICS_PIPELINE_STATE (gen9/d3d12_xs.h;
// resolved by gfxPipelineCache_IndexEntries 0x14248f680 including slot 6 at 0x14248f86f): 0 PS, 1 VS, 2 GS (NGG mesh),
// 3 ES, 4 HS, 5 LS, 6 FS (driver-synthesized vertex fetch shader, no DXBC/HASH stage blob). A compute record's layout
// blob is its last u32. Stage and layout blobs end in the 16-byte digest of the HASH part of the container the console
// compiled them from, which is how a cache entry names the program the game creates.

#include "shipped.h"

#include "diag/diag.h"
#include "gfx/desc/pipeline_desc.h"
#include "os/file.h"
#include "os/mapped_file.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <unordered_map>
#include <zlib.h>

namespace host::app {
namespace {

uint32_t u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
uint64_t u64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}
// The program's hash as the graphics layer keys it: through its own decoder.
uint64_t program_hash(const std::vector<uint8_t>& c) {
    gfx::D3D12ComputePipelineStateDesc d{};
    d.cs = {c.data(), c.size()};
    gfx::ComputePipelineDesc out;
    gfx::decode_compute_pipeline_desc(d, out, 0);
    return out.cs.hash_fnv1a;
}

// The archive file, mapped read-only for the reading.
struct Mapped {
    os::MappedFile mf;
    const uint8_t* p = nullptr;
    size_t n = 0;
    explicit Mapped(const std::filesystem::path& path) : mf(path), p(mf.data()), n(mf.size()) {}
    bool holds(const ArchiveEntry& e) const { return p && e.offset + e.stored <= n; }
};

// The cache entry: zlib streams one after another, each starting on a 16-byte boundary of the entry, together the
// entry's size (the package index reads the same chunks from the archive's table of contents: 4,205, of 64 KiB each
// but the last).
std::string inflate_chunks(const uint8_t* span, const ArchiveEntry& e, std::vector<uint8_t>& out) {
    out.resize(e.size);
    uint64_t in = 0, produced = 0;
    while (produced < e.size) {
        z_stream z{};
        if (inflateInit(&z) != Z_OK)
            return "zlib";
        z.next_in = const_cast<uint8_t*>(span + in);
        z.avail_in = uInt(std::min<uint64_t>(e.stored - in, 1u << 30));
        z.next_out = out.data() + produced;
        z.avail_out = uInt(std::min<uint64_t>(e.size - produced, 1u << 30));
        const int r = inflate(&z, Z_FINISH);
        const uint64_t used = z.total_in, made = z.total_out;
        inflateEnd(&z);
        if (r != Z_STREAM_END)
            return "the pipeline cache's chunk at +" + std::to_string(in) + " is not a whole zlib stream";
        produced += made;
        in = (in + used + 15) & ~uint64_t(15);
        if (in > e.stored)
            return "the pipeline cache's chunks run past the entry";
    }
    if (in != e.stored)
        return "the pipeline cache's chunks end " + std::to_string(e.stored - in) + " bytes before the entry does";
    return "";
}

// The 16-byte digest a stage (kind 2) or compute layout (kind 3) blob ends in: a 16- or 24-byte head ending in 0x40,
// then 32-byte tagged words 0x41 and 0x42, then tag 0x43 and the digest.
bool blob_digest(const uint8_t* y, uint32_t n, uint8_t out[16]) {
    const uint32_t head = !n ? 0 : y[0] == 2 ? 16 : y[0] == 3 ? 24 : 0;
    if (!head || n < head || y[head - 4] != 0x40)
        return false;
    for (uint32_t o = head; o + 4 <= n;) {
        const uint32_t tag = u32(y + o);
        if (tag == 0x41 || tag == 0x42) {
            o += 32;
            continue;
        }
        if (tag != 0x43 || o + 20 > n)
            return false;
        std::memcpy(out, y + o + 4, 16);
        return true;
    }
    return false;
}

// A DXBC container's part by its four-character name: its data and size.
bool container_part(const uint8_t* d, size_t n, const char name[4], const uint8_t*& data, uint32_t& size) {
    if (n < 32 || std::memcmp(d, "DXBC", 4) != 0)
        return false;
    const uint32_t parts = u32(d + 28);
    for (uint32_t k = 0; k < parts && 32 + 4 * k + 4 <= n; ++k) {
        const uint32_t off = u32(d + 32 + 4 * k);
        if (off + 8 > n || std::memcmp(d + off, name, 4) != 0)
            continue;
        size = u32(d + off + 4);
        if (off + 8 + uint64_t(size) > n)
            return false;
        data = d + off + 8;
        return true;
    }
    return false;
}

// An SGD5 program record found by its shape (as the translator's corpus scan finds them, tools/xlat.cpp
// scan_archive): u32 0x000ddce7 at `at`, the same u32 n before and after it, the kind and the name's NUL before that,
// the printable name and its length byte. Returns the record's end, or 0.
struct Record {
    std::string name;
    uint64_t start = 0, deflate = 0, key = 0;
    uint32_t stored = 0, size = 0;
    bool ps_osg_known = false;
    bool ps_can_dual_src = false;
    uint32_t ps_default_num_rts = 0;
    uint32_t ps_default_rt_formats[8] = {};
};

bool ieq_ascii_local(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size())
        return false;
    for (size_t i = 0; i < a.size(); ++i) {
        auto lo = [](unsigned char c) noexcept -> unsigned char {
            return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c + ('a' - 'A')) : c;
        };
        if (lo(static_cast<unsigned char>(a[i])) != lo(static_cast<unsigned char>(b[i])))
            return false;
    }
    return true;
}

uint32_t dxgi_default_format_of(uint32_t component_type) noexcept {
    return component_type == 1 ? 3u : component_type == 2 ? 4u : 2u;
}
size_t parse_record(const uint8_t* d, size_t n, size_t at, Record& r) {
    if (at < 8 || at + 12 > n || u32(d + at - 4) != u32(d + at + 4) || d[at - 6] != 0)
        return 0;
    const uint32_t stored = u32(d + at - 4);
    const size_t name_end = at - 6;
    size_t s = name_end;
    while (s > 0 && name_end - s < 254 && d[s - 1] >= 0x20 && d[s - 1] <= 0x7e)
        --s;
    if (s == 0 || s == name_end)
        return 0;
    // the length byte may itself be printable: the longest name whose length byte fits
    for (size_t len_at = s - 1; len_at + 1 < name_end; ++len_at) {
        if (d[len_at] < 2 || d[len_at] != name_end - len_at)
            continue;
        const size_t end = at + stored + 8 + 0x90 + 4;
        if (stored < 12 || end > n)
            return 0;
        r.name.assign(reinterpret_cast<const char*>(d + len_at + 1), name_end - len_at - 1);
        r.start = len_at;
        r.deflate = at + 12;
        r.stored = stored - 12;
        r.size = u32(d + at + 8);
        r.key = u64(d + at + stored);
        const uint32_t m = u32(d + end - 4);
        return end + m <= n ? end + m : 0;
    }
    return 0;
}

struct DigestKey {
    uint64_t lo, hi;
    bool operator==(const DigestKey&) const = default;
};
struct DigestHash {
    size_t operator()(const DigestKey& k) const noexcept { return size_t(k.lo ^ (k.hi * 0x9e3779b97f4a7c15ull)); }
};
DigestKey digest_key(const uint8_t d[16]) {
    return {u64(d), u64(d + 8)};
}

} // namespace

ShippedArchive package_shaders_archive() {
    return {{0x10579000, 137521488, 275540780}, {0x10287000, 3086896, 3086891}, {0x9000, 271048480, 271048467}};
}

// Read, two ways that agree: joining the cache's records with the game's captured warm-up through their shared vertex
// and mesh programs (11 of the 18 keys, 24,831 of 25,471 records, each key one flag set in every join), and the state
// blob's PA_CL_CLIP_CNTL (ZCLIP_NEAR/FAR_DISABLE, 0x0c000000) and PA_SC_CONSERVATIVE_RASTERIZATION_CNTL (0x00e00441
// against the default 0x00100000) in the layouts where their offsets are known. The keys not listed are the defaults,
// the largest unseen one (617 records) included; two single records stay unread (0x47282ed8386587a4 has its depth clip
// off, its conservative word unknown; 0x146816453f73f91d).
uint8_t raster_flags_of_key(uint64_t raster_key) {
    switch (raster_key) {
    case 0x91f4932265023780ull:
    case 0xe71c5176fc16609full:
        return raster_conservative;
    case 0x311fefb05063f113ull:
        return raster_conservative | raster_no_depth_clip;
    case 0x015b969af25a9ed3ull:
    case 0x47282ed8386587a4ull:
        return raster_no_depth_clip;
    }
    return 0;
}

const char* stage_kind_name(StageKind k) {
    static const char* const names[] = {"compute", "vertex", "mesh", "pixel"};
    return names[size_t(k)];
}

std::string inflate_container(const uint8_t* deflate, uint32_t stored, uint32_t size, std::vector<uint8_t>& out) {
    out.resize(size);
    z_stream z{};
    if (inflateInit2(&z, -15) != Z_OK)
        return "zlib";
    z.next_in = const_cast<uint8_t*>(deflate);
    z.avail_in = stored;
    z.next_out = out.data();
    z.avail_out = size;
    const bool ok = inflate(&z, Z_FINISH) == Z_STREAM_END && z.total_out == size;
    inflateEnd(&z);
    if (!ok || size < 32 || std::memcmp(out.data(), "DXBC", 4) != 0 || u32(out.data() + 0x18) != size)
        return "the record does not inflate to a DXBC container of its stated size";
    return "";
}

bool container_signature(const std::vector<uint8_t>& c, const char part[4], std::vector<SignatureElement>& out) {
    const uint8_t* p;
    uint32_t n;
    out.clear();
    if (!container_part(c.data(), c.size(), part, p, n) || n < 8)
        return false;
    const uint32_t count = u32(p), first = u32(p + 4); // ISG1/OSG1: 32-byte elements, names inside the part
    if (first + uint64_t(count) * 32 > n)
        return false;
    for (uint32_t i = 0; i < count; ++i) {
        const uint8_t* e = p + first + 32 * i;
        const uint32_t name = u32(e + 4);
        if (name >= n)
            return false;
        SignatureElement s;
        s.semantic.assign(reinterpret_cast<const char*>(p + name),
                          strnlen(reinterpret_cast<const char*>(p + name), n - name));
        s.index = u32(e + 8);
        s.system_value = u32(e + 12);
        s.component_type = u32(e + 16);
        s.reg = u32(e + 20);
        s.mask = e[24];
        out.push_back(std::move(s));
    }
    return true;
}

uint64_t shipped_content_key(const std::filesystem::path& rpf, const ArchiveEntry& cache) {
    std::vector<uint8_t> in(std::min<uint64_t>(cache.stored, 1u << 16)), head(0x80);
    const os::Fd fd = os::open_read(rpf);
    if (fd == os::kNoFd)
        return 0;
    const bool read = os::read_at(fd, in.data(), in.size(), cache.offset);
    os::close(fd);
    z_stream z{};
    if (!read || inflateInit(&z) != Z_OK)
        return 0;
    z.next_in = in.data();
    z.avail_in = uInt(in.size());
    z.next_out = head.data();
    z.avail_out = uInt(head.size());
    inflate(&z, Z_SYNC_FLUSH);
    const bool whole = z.total_out == head.size();
    inflateEnd(&z);
    return whole && u32(head.data()) == 0x09005350 ? u64(head.data() + 0x48) : 0;
}

std::vector<uint8_t> shipped_container(os::Fd rpf_fd, const ShippedStage& s) {
    if (rpf_fd == os::kNoFd)
        return {};
    std::vector<uint8_t> packed(s.stored), out;
    if (!os::read_at(rpf_fd, packed.data(), s.stored, s.deflate) ||
        !inflate_container(packed.data(), s.stored, s.size, out).empty() || program_hash(out) != s.hash)
        return {};
    return out;
}

std::vector<uint8_t> shipped_container(const std::filesystem::path& rpf, const ShippedStage& s) {
    const os::Fd fd = os::open_read(rpf);
    if (fd == os::kNoFd)
        return {};
    std::vector<uint8_t> out = shipped_container(fd, s);
    os::close(fd);
    return out;
}

ShippedList read_shipped_list(const std::filesystem::path& rpf, const ShippedArchive& at) {
    ShippedList L;
    const Mapped m(rpf);
    if (!m.p) {
        L.bad = "cannot read " + rpf.string();
        return L;
    }
    if (!m.holds(at.cache) || !m.holds(at.init_group) || !m.holds(at.main_group)) {
        L.bad = rpf.string() + " is shorter than the files it should hold";
        return L;
    }
    // 1. Every program record of the two shader groups, with its container's digest and hash.
    std::vector<Record> recs;
    std::vector<uint8_t> dig; // 16 bytes a record
    std::vector<uint64_t> hashes;
    std::unordered_map<DigestKey, std::vector<uint32_t>, DigestHash> by_digest;
    for (const ArchiveEntry* g : {&at.init_group, &at.main_group}) {
        const uint8_t* d = m.p + g->offset;
        if (g->size < 4 || g->size > g->stored || std::memcmp(d, "SGD5", 4) != 0) {
            L.bad = "shaders.rpf+0x" + std::to_string(g->offset) + " is not an SGD5 shader group";
            return L;
        }
        static const uint8_t magic[4] = {0xe7, 0xdc, 0x0d, 0x00};
        std::vector<uint8_t> c;
        for (size_t pos = 0; pos + 16 < g->size;) {
            const uint8_t* hit = std::search(d + pos, d + g->size, magic, magic + 4);
            if (hit == d + g->size)
                break;
            Record r;
            const size_t next = parse_record(d, g->size, size_t(hit - d), r);
            if (!next || !inflate_container(d + r.deflate, r.stored, r.size, c).empty()) {
                pos = size_t(hit - d) + 1;
                continue;
            }
            pos = next;
            const uint8_t* h;
            uint32_t hn;
            uint8_t digest[16] = {};
            if (container_part(c.data(), c.size(), "HASH", h, hn) && hn >= 20)
                std::memcpy(digest, h + 4, 16);
            {
                std::vector<SignatureElement> osg;
                r.ps_osg_known = true;
                if (container_signature(c, "OSG1", osg)) {
                    uint8_t target_mask = 0;
                    bool rt0_is_float = true;
                    for (const SignatureElement& e : osg) {
                        if (e.index >= 8u)
                            continue;
                        if (e.system_value == 64u /*D3D_NAME_TARGET*/ || ieq_ascii_local(e.semantic, "SV_Target")) {
                            target_mask |= uint8_t(1u << e.index);
                            if (e.index == 0u)
                                rt0_is_float = (e.component_type != 1u && e.component_type != 2u);
                        }
                        if (ieq_ascii_local(e.semantic, "SV_Target")) {
                            r.ps_default_rt_formats[e.index] = dxgi_default_format_of(e.component_type);
                            r.ps_default_num_rts = std::max(r.ps_default_num_rts, e.index + 1u);
                        }
                    }
                    for (uint32_t i = 0; i < r.ps_default_num_rts; ++i)
                        if (!r.ps_default_rt_formats[i])
                            r.ps_default_rt_formats[i] = 2u;
                    r.ps_can_dual_src = (target_mask == 0x3u) && rt0_is_float;
                }
            }
            r.start += g->offset;
            r.deflate += g->offset;
            by_digest[digest_key(digest)].push_back(uint32_t(recs.size()));
            dig.insert(dig.end(), digest, digest + 16);
            hashes.push_back(program_hash(c));
            recs.push_back(std::move(r));
        }
    }
    L.records_scanned = uint32_t(recs.size());

    // 2. The cache.
    std::vector<uint8_t> cache;
    if (std::string why = inflate_chunks(m.p + at.cache.offset, at.cache, cache); !why.empty()) {
        L.bad = why;
        return L;
    }
    const uint8_t* c = cache.data();
    if (cache.size() < 0x80 || u32(c) != 0x09005350) {
        L.bad = "the pipeline cache has no header (u32 0x09005350)";
        return L;
    }
    L.content_key = u64(c + 0x48);
    L.graphics = u32(c + 0x50);
    L.compute = u32(c + 0x54);
    const uint64_t blobs = u32(c + 0x58), programs = u32(c + 0x5c), blob_bytes = u32(c + 0x60),
                   code_bytes = u32(c + 0x64);
    const uint64_t g_at = 0x80, c_at = g_at + 0x70ull * L.graphics, bt_at = c_at + 0x18ull * L.compute,
                   pt_at = bt_at + 8 * blobs, bd_at = pt_at + 8 * programs, end = bd_at + blob_bytes + code_bytes;
    if (end != cache.size()) {
        L.bad =
            "the pipeline cache is " + std::to_string(cache.size()) + " bytes, its header gives " + std::to_string(end);
        return L;
    }
    auto digest_of = [&](uint32_t blob, uint8_t out[16]) {
        if (blob >= blobs)
            return false;
        const uint32_t off = u32(c + bt_at + 8 * blob), n = u32(c + bt_at + 8 * blob + 4);
        return off + uint64_t(n) <= blob_bytes && blob_digest(c + bd_at + off, n, out);
    };

    // 3. The join: each stage the cache names, by digest (and by the record's key where the cache gives one).
    std::map<std::pair<uint32_t, StageKind>, uint32_t> stage_of; // (record, kind) -> index in `found`
    std::vector<ShippedStage> found;
    std::unordered_map<DigestKey, bool, DigestHash> named[4];
    std::vector<std::vector<uint32_t>> pairs; // per found stage: its pre-raster partners (found indexes)
    auto add = [&](const uint8_t digest[16], StageKind k, uint64_t key) {
        std::vector<uint32_t> out;
        const DigestKey dk = digest_key(digest);
        const auto it = by_digest.find(dk);
        named[size_t(k)][dk] = it != by_digest.end();
        if (it == by_digest.end())
            return out;
        std::vector<uint32_t> pick;
        for (uint32_t r : it->second)
            if (recs[r].key == key)
                pick.push_back(r);
        if (pick.empty())
            pick = it->second;
        for (uint32_t r : pick) {
            auto [s, fresh] = stage_of.emplace(std::pair{r, k}, uint32_t(found.size()));
            if (fresh) {
                ShippedStage st;
                st.kind = k;
                st.name = recs[r].name;
                st.record = recs[r].start;
                st.deflate = recs[r].deflate;
                st.stored = recs[r].stored;
                st.size = recs[r].size;
                st.key = recs[r].key;
                st.hash = hashes[r];
                std::memcpy(st.digest, &dig[16 * size_t(r)], 16);
                st.ps_osg_known = recs[r].ps_osg_known;
                st.ps_can_dual_src = recs[r].ps_can_dual_src;
                st.ps_default_num_rts = recs[r].ps_default_num_rts;
                std::memcpy(st.ps_default_rt_formats, recs[r].ps_default_rt_formats, sizeof st.ps_default_rt_formats);
                found.push_back(std::move(st));
                pairs.emplace_back();
            }
            out.push_back(s->second);
        }
        return out;
    };
    for (uint32_t i = 0; i < L.compute; ++i) {
        const uint8_t* e = c + c_at + 0x18ull * i;
        uint8_t d[16];
        if (digest_of(u32(e + 0x14), d))
            add(d, StageKind::compute, u64(e));
    }
    uint32_t unhandled_with_blob[4] = {};
    for (uint32_t i = 0; i < L.graphics; ++i) {
        const uint8_t* e = c + g_at + 0x70ull * i;
        const uint64_t first = u64(e + 0x10);
        bool has[7] = {};
        std::vector<uint32_t> pre, pix;
        for (int k = 0; k < 7; ++k) {
            const uint32_t prog = u32(e + 0x38 + 8 * k), blob = u32(e + 0x3c + 8 * k);
            has[k] = prog != 0xffffffffu;
            if (k >= 3) {
                const bool has_blob = blob != 0xffffffffu;
                // Slots 3..5 (ES, HS, LS) are real shader stages; slot 6 (FS) is a driver-synthesized vertex fetch
                // subroutine with no stage blob (blob == 0xffffffffu). Flag any populated ES/HS/LS or digest-bearing FS
                // so a build that starts using those slots never silently drops them.
                if ((k < 6 && (has[k] || has_blob)) || (k == 6 && has_blob)) {
                    ++L.unhandled_slots[k - 3];
                    unhandled_with_blob[k - 3] += has_blob;
                }
                continue;
            }
            uint8_t d[16];
            if (!has[k] || !digest_of(blob, d))
                continue;
            const StageKind kind = k == 0 ? StageKind::pixel : k == 1 ? StageKind::vertex : StageKind::mesh;
            std::vector<uint32_t> s = add(d, kind, k == 0 ? 0 : first);
            (k == 0 ? pix : pre).insert((k == 0 ? pix : pre).end(), s.begin(), s.end());
        }
        L.slot6 += has[6];
        if (const uint8_t flags = raster_flags_of_key(u64(e + 0x28)))
            for (uint32_t v : pre)
                if (std::find(found[v].raster.begin(), found[v].raster.end(), flags) == found[v].raster.end())
                    found[v].raster.push_back(flags);
        const int set = has[3] || has[4] || has[5] || has[6] ? 4
                        : has[0] && has[1]                   ? 0
                        : has[0] && has[2]                   ? 1
                        : has[2]                             ? 2
                        : has[1]                             ? 3
                                                             : 4;
        ++L.records_by_set[set];
        for (uint32_t p : pix)
            for (uint32_t v : pre)
                if (std::find(pairs[p].begin(), pairs[p].end(), v) == pairs[p].end())
                    pairs[p].push_back(v);
    }
    static constexpr const char* kExtraSlotNames[4] = {"ES", "HS", "LS", "FS"};
    for (int j = 0; j < 4; ++j) {
        if (L.unhandled_slots[j] != 0)
            DIAG(shipped_unhandled_stage_slot, "slot=%d stage=%s records=%u with_blob=%u", j + 3, kExtraSlotNames[j],
                 L.unhandled_slots[j], unhandled_with_blob[j]);
    }
    for (int k = 0; k < 4; ++k) {
        L.digests[k] = uint32_t(named[k].size());
        for (const auto& [_, has] : named[k])
            L.orphans[k] += !has;
    }
    // 4. In kind order, each kind by first use; a pixel stage's partners renumbered with it.
    std::vector<uint32_t> order(found.size()), where(found.size());
    for (uint32_t i = 0; i < order.size(); ++i)
        order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return found[a].kind < found[b].kind; });
    for (uint32_t i = 0; i < order.size(); ++i)
        where[order[i]] = i;
    L.stages.reserve(found.size());
    for (uint32_t i : order) {
        L.stages.push_back(std::move(found[i]));
        for (uint32_t v : pairs[i])
            L.stages.back().partners.push_back(where[v]);
    }
    return L;
}

} // namespace host::app
