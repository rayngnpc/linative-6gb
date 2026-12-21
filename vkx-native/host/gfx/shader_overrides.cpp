#include "gfx/shader_overrides.h"

#include "os/file.h"

#include <zstd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <span>
#include <thread>
#include <unordered_map>

namespace host::gfx {
namespace {

#include "builtin_shader_overrides.inc"

constexpr uint32_t kSpirvMagic = 0x07230203u;
constexpr uint32_t kMaxSpirvBytes = 64u * 1024u * 1024u;
constexpr uint32_t kMaxDescBytes = 1024u * 1024u;
constexpr uint64_t kStageSeed = 0x5350565354414745ull;
constexpr char kPackName[] = "shader_overrides.pak";

// --- `shader_overrides.pak` (little-endian, as every host target is) ---
// [PackHeader][Zstd frames, one per payload][PackEntry x entry_count, ascending hash] — the table of contents ends the
// file. Every digest is the one load_shader_overrides gives the same bytes as loose files, so a pack and its loose
// files produce identical cache keys. `meta_digest` covers the header (that field zeroed) and the table of contents;
// each payload is checked when it is decompressed (Zstd frame checksum, exact size, SPIR-V magic, and its digest).
static_assert(std::endian::native == std::endian::little);
constexpr char kPackMagic[8] = {'V', 'K', 'X', '6', 'O', 'V', 'P', '1'};
constexpr uint32_t kPackVersionV1 = 1;
constexpr uint32_t kPackVersionV2 = 2;
constexpr uint64_t kPackMetaSeed = 0x47544136'4f565031ull;
constexpr uint32_t kMaxPackEntries = 1u << 22;

struct PackHeader {
    char magic[8];
    uint32_t version;
    uint32_t entry_count;
    uint64_t toc_offset;
    uint64_t toc_bytes;
    uint64_t external_digest; // the loose-file external_digest of exactly these entries
    uint64_t meta_digest;
    uint64_t reserved[2];
};
static_assert(sizeof(PackHeader) == 64);

struct PackBlob {
    uint64_t offset; // 0 with both sizes 0 when absent
    uint32_t zsize;
    uint32_t usize;
};
static_assert(sizeof(PackBlob) == 16);

struct PackEntryV1 {
    uint64_t hash;
    uint64_t digest;
    uint64_t batched_digest; // 0 when the entry has no `.batched.spv`
    PackBlob spirv;
    PackBlob desc;
    PackBlob batched;
};
static_assert(sizeof(PackEntryV1) == 72);

struct PackEntry {
    uint64_t hash;
    uint64_t digest;
    uint64_t batched_digest; // 0 when the entry has no `.batched.spv`
    uint64_t batched_family_id;
    uint32_t batched_variant_id;
    uint32_t batched_flags;
    PackBlob spirv;
    PackBlob desc;
    PackBlob batched;
    PackBlob batched_desc;
};
static_assert(sizeof(PackEntry) == 104);

uint64_t fnv1a_bytes(const void* data, size_t n, uint64_t seed) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

std::string hex16_for_hash(uint64_t hash) {
    char buf[20];
    std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(hash));
    return std::string(buf, 16);
}

bool is_hex16_spv_filename(std::string_view name) noexcept {
    if (name.size() != 20 || name.substr(16) != ".spv")
        return false;
    for (size_t i = 0; i < 16; ++i) {
        const char c = name[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')))
            return false;
    }
    return true;
}

// Reads and validates a SPIR-V binary override file (size >= 20, size % 4 == 0, magic == 0x07230203).
// When the file does not exist, returns false with `out_err` empty; when present but malformed, returns false with a
// diagnostic in `out_err`.
bool read_valid_spirv_file(const std::string& path, std::vector<uint32_t>& out_words, std::string& out_err) {
    out_words.clear();
    out_err.clear();
    errno = 0;
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        if (errno != ENOENT)
            out_err = std::string("fopen failed: ") + std::strerror(errno);
        return false;
    }
    if (std::fseek(fp, 0, SEEK_END) != 0) {
        std::fclose(fp);
        out_err = "fseek failed";
        return false;
    }
    const long sz_l = std::ftell(fp);
    if (sz_l < 0 || std::fseek(fp, 0, SEEK_SET) != 0) {
        std::fclose(fp);
        out_err = "ftell/rewind failed";
        return false;
    }
    const size_t sz = static_cast<size_t>(sz_l);
    if (sz < 20) {
        std::fclose(fp);
        out_err = "size < 20 bytes";
        return false;
    }
    if ((sz % 4) != 0) {
        std::fclose(fp);
        out_err = "size not a multiple of 4";
        return false;
    }
    if (sz > kMaxSpirvBytes) {
        std::fclose(fp);
        out_err = "size exceeds 64 MiB limit";
        return false;
    }
    std::vector<uint32_t> words(sz / 4);
    const size_t got = std::fread(words.data(), 1, sz, fp);
    std::fclose(fp);
    if (got != sz) {
        out_err = "short read";
        return false;
    }
    if (words[0] != kSpirvMagic) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "bad SPIR-V magic 0x%08x", words[0]);
        out_err = buf;
        return false;
    }
    out_words = std::move(words);
    return true;
}

bool read_optional_text_file(const std::string& path, std::string& out_text, std::string& out_err) {
    out_text.clear();
    out_err.clear();
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        if (errno != ENOENT)
            out_err = std::string("cannot open .desc: ") + std::strerror(errno);
        return false;
    }
    if (std::fseek(fp, 0, SEEK_END) != 0) {
        out_err = "cannot seek .desc";
        std::fclose(fp);
        return false;
    }
    const long sz_l = std::ftell(fp);
    if (sz_l < 0 || sz_l > long(kMaxDescBytes) || std::fseek(fp, 0, SEEK_SET) != 0) {
        out_err = sz_l > long(kMaxDescBytes) ? ".desc exceeds size limit" : "cannot size .desc";
        std::fclose(fp);
        return false;
    }
    if (sz_l == 0) {
        std::fclose(fp);
        return true;
    }
    out_text.resize(static_cast<size_t>(sz_l));
    const size_t got = std::fread(out_text.data(), 1, out_text.size(), fp);
    std::fclose(fp);
    if (got != out_text.size()) {
        out_text.clear();
        out_err = "short read of .desc";
        return false;
    }
    return true;
}

// The bytes behind a stage's digests.
struct StageView {
    std::span<const uint32_t> spirv;
    std::string_view description;
    std::span<const uint32_t> batched;
    std::string_view batched_description;
    uint64_t batched_family_id = 0;
    uint32_t batched_variant_id = 0;
    uint32_t batched_flags = 0;
};

// Keep the global digest compatible with existing certifications and domain-separate each stage's digest.
// When no `.batched.spv` (or v2 family metadata) is present, `hash_override` produces the exact legacy digest.
uint64_t hash_override(std::string_view name, const StageView& stage, uint64_t seed) {
    uint64_t h = fnv1a_bytes(name.data(), name.size(), seed);
    h = fnv1a_bytes(stage.spirv.data(), stage.spirv.size() * 4, h ^ 0x9e3779b97f4a7c15ull);
    const uint8_t has_desc = !stage.description.empty();
    h = fnv1a_bytes(&has_desc, 1, h ^ 0xd35c51deca2e0001ull);
    if (has_desc)
        h = fnv1a_bytes(stage.description.data(), stage.description.size(), h ^ 0xd35c51deca2e0002ull);
    if (!stage.batched.empty())
        h = fnv1a_bytes(stage.batched.data(), stage.batched.size() * 4, h ^ 0xba7c4ed5b1a70001ull);
    if (!stage.batched_description.empty())
        h = fnv1a_bytes(stage.batched_description.data(), stage.batched_description.size(), h ^ 0xba7c4ed5d35c0003ull);
    if (stage.batched_family_id || stage.batched_variant_id || stage.batched_flags) {
        const uint64_t meta[2] = {stage.batched_family_id,
                                  uint64_t(stage.batched_variant_id) | (uint64_t(stage.batched_flags) << 32)};
        h = fnv1a_bytes(meta, sizeof meta, h ^ 0xfa31170b57a6e004ull);
    }
    return h;
}

uint64_t hash_batched_override(std::string_view name, std::span<const uint32_t> batched, std::string_view description,
                               uint64_t family_id = 0, uint32_t variant_id = 0, uint32_t flags = 0,
                               bool has_separate_batched_desc = false) {
    uint64_t h = fnv1a_bytes(name.data(), name.size(), 0x5350564241544348ull);
    h = fnv1a_bytes(batched.data(), batched.size() * 4, h ^ 0x9e3779b97f4a7c15ull);
    const uint8_t has_desc = !description.empty();
    h = fnv1a_bytes(&has_desc, 1, h ^ 0xd35c51deca2e0001ull);
    if (has_desc)
        h = fnv1a_bytes(description.data(), description.size(), h ^ 0xd35c51deca2e0002ull);
    if (family_id || variant_id || flags || has_separate_batched_desc) {
        const uint64_t meta[3] = {family_id, uint64_t(variant_id) | (uint64_t(flags) << 32),
                                  uint64_t(has_separate_batched_desc ? 1u : 0u)};
        h = fnv1a_bytes(meta, sizeof meta, h ^ 0xfa31170b00000001ull);
    }
    return h ? h : 1;
}

bool parse_batched_meta_text(std::string_view text, uint64_t& family_id, uint32_t& variant_id, uint32_t& flags,
                             std::string& err) {
    family_id = 0;
    variant_id = 0;
    flags = 0;
    err.clear();
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r' || text.back() == ' ' || text.back() == '\t'))
        text.remove_suffix(1);
    while (!text.empty() && (text.front() == ' ' || text.front() == '\t'))
        text.remove_prefix(1);
    const size_t sp1 = text.find(' ');
    const size_t sp2 = (sp1 == std::string_view::npos) ? std::string_view::npos : text.find(' ', sp1 + 1);
    if (sp1 == std::string_view::npos || sp2 == std::string_view::npos || sp1 != 16) {
        err = "malformed .batched.meta (expected '<16-hex-family> <u32-variant> <u32-flags>')";
        return false;
    }
    const auto [p0, e0] = std::from_chars(text.data(), text.data() + sp1, family_id, 16);
    const auto [p1, e1] = std::from_chars(text.data() + sp1 + 1, text.data() + sp2, variant_id, 10);
    const auto [p2, e2] = std::from_chars(text.data() + sp2 + 1, text.data() + text.size(), flags, 10);
    if (e0 != std::errc{} || p0 != text.data() + sp1 || e1 != std::errc{} || p1 != text.data() + sp2 ||
        e2 != std::errc{} || p2 != text.data() + text.size()) {
        err = "invalid number in .batched.meta";
        return false;
    }
    return true;
}

uint64_t stage_digest(uint64_t hash, const StageView& stage) {
    const uint64_t h = hash_override(hex16_for_hash(hash) + ".spv", stage, kStageSeed);
    return h ? h : 1;
}

uint64_t hash_spirv_content_id(std::span<const uint32_t> words) noexcept {
    if (words.empty())
        return 0;
    const uint64_t h =
        fnv1a_bytes(words.data(), words.size() * sizeof(uint32_t), 0x737076636f6e7431ull ^ uint64_t(words.size()));
    return h ? h : 1;
}

uint64_t pack_spirv_blob_id(uint64_t pack_digest, const PackBlob& blob) noexcept {
    if (blob.usize == 0)
        return 0;
    const uint64_t rec[2] = {blob.offset, (uint64_t(blob.zsize) << 32) | uint64_t(blob.usize)};
    const uint64_t h = fnv1a_bytes(rec, sizeof rec, pack_digest ^ 0x5041434b53505631ull);
    return h ? h : 1;
}

StageView view_of(const ShaderOverride& s) {
    return {s.spirv,
            s.description,
            s.batched_spirv,
            s.batched_description,
            s.batched_family_id,
            s.batched_variant_id,
            s.batched_flags};
}

// Every `pread`, whatever its size, lands whole or fails.
bool read_exact(os::Fd fd, void* dst, size_t len, uint64_t offset) {
    auto* p = static_cast<uint8_t*>(dst);
    while (len > 0) {
        const os::IoResult r = os::pread_unpositioned_fd(fd, p, std::min<size_t>(len, size_t(1) << 30), offset);
        if (r.value <= 0)
            return false;
        p += r.value;
        offset += uint64_t(r.value);
        len -= size_t(r.value);
    }
    return true;
}

struct DCtxFree {
    void operator()(ZSTD_DCtx* c) const noexcept { ZSTD_freeDCtx(c); }
};
struct CCtxFree {
    void operator()(ZSTD_CCtx* c) const noexcept { ZSTD_freeCCtx(c); }
};

} // namespace

class ShaderOverridePack {
  public:
    ShaderOverridePack(std::filesystem::path path, os::Fd fd, uint64_t external_digest, std::vector<PackEntry> entries)
        : path_(std::move(path)), fd_(fd), external_digest_(external_digest), entries_(std::move(entries)) {}
    ~ShaderOverridePack() { os::close(fd_); }
    ShaderOverridePack(const ShaderOverridePack&) = delete;
    ShaderOverridePack& operator=(const ShaderOverridePack&) = delete;

    const std::filesystem::path& path() const { return path_; }
    uint64_t external_digest() const { return external_digest_; }
    const std::vector<PackEntry>& entries() const { return entries_; }

    bool read_raw(const PackBlob& blob, std::vector<uint8_t>& out, std::string& error) const {
        if (blob.zsize == 0) {
            out.clear();
            return true;
        }
        out.resize(blob.zsize);
        if (!read_exact(fd_, out.data(), out.size(), blob.offset)) {
            out.clear();
            error = "short read at offset " + std::to_string(blob.offset);
            return false;
        }
        return true;
    }

    // Decompresses `blob` into exactly `blob.usize` bytes at `dst`. Thread-safe: positionless reads, and a Zstd
    // context per thread.
    bool read(const PackBlob& blob, void* dst, std::string& error) const {
        std::vector<uint8_t> frame(blob.zsize);
        if (!read_exact(fd_, frame.data(), frame.size(), blob.offset)) {
            error = "short read at offset " + std::to_string(blob.offset);
            return false;
        }
        thread_local std::unique_ptr<ZSTD_DCtx, DCtxFree> dctx{ZSTD_createDCtx()};
        if (!dctx) {
            error = "ZSTD_createDCtx failed";
            return false;
        }
        const size_t got = ZSTD_decompressDCtx(dctx.get(), dst, blob.usize, frame.data(), frame.size());
        if (ZSTD_isError(got)) {
            error = std::string("zstd: ") + ZSTD_getErrorName(got);
            return false;
        }
        if (got != blob.usize) {
            error = "decompressed " + std::to_string(got) + " bytes, expected " + std::to_string(blob.usize);
            return false;
        }
        return true;
    }

  private:
    std::filesystem::path path_;
    os::Fd fd_;
    uint64_t external_digest_;
    std::vector<PackEntry> entries_;
};

namespace {

bool read_pack_words(const ShaderOverridePack& pack, const PackBlob& blob, std::vector<uint32_t>& out,
                     std::string& error) {
    out.resize(blob.usize / 4);
    if (!pack.read(blob, out.data(), error))
        return false;
    if (out[0] != kSpirvMagic) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "bad SPIR-V magic 0x%08x", out[0]);
        error = buf;
        return false;
    }
    return true;
}

bool read_pack_text(const ShaderOverridePack& pack, const PackBlob& blob, std::string& out, std::string& error) {
    out.resize(blob.usize);
    return blob.usize == 0 || pack.read(blob, out.data(), error);
}

// A stage's bytes, owned only when they had to be decompressed from a pack.
struct StageBytes {
    std::vector<uint32_t> spirv;
    std::string description;
    std::vector<uint32_t> batched;
    std::string batched_description;
};

// Every byte behind `stage.digest`: views into `stage` itself, or its packed entry decompressed into `storage` and
// checked against that digest.
bool stage_view(const ShaderOverride& stage, StageBytes& storage, StageView& view, std::string& error) {
    if (!stage.pack) {
        view = view_of(stage);
        return true;
    }
    const PackEntry& e = stage.pack->entries()[stage.pack_entry];
    const ShaderOverridePack& p = *stage.pack;
    if (!read_pack_words(p, e.spirv, storage.spirv, error) || !read_pack_text(p, e.desc, storage.description, error) ||
        (e.batched.usize && !read_pack_words(p, e.batched, storage.batched, error)) ||
        (e.batched_desc.usize && !read_pack_text(p, e.batched_desc, storage.batched_description, error)))
        return false;
    view = {storage.spirv,       storage.description,  storage.batched, storage.batched_description,
            e.batched_family_id, e.batched_variant_id, e.batched_flags};
    if (stage_digest(e.hash, view) != stage.digest) {
        error = "packed bytes do not match their digest";
        return false;
    }
    return true;
}

using StageList = std::vector<std::pair<uint64_t, const ShaderOverride*>>;

// Effective digest over all valid stages (sorted by hash). Because each stage's `digest` already hashes its complete
// `.spv` + `.desc` + `.batched.spv` bytes, folding `(hash, stage.digest)` produces the exact same provider digest for
// loose files, packed files, and loose-over-pack overlays in O(entries) with zero payload reads.
constexpr uint64_t kEffectiveDigestSeed = 0x5350564f56455231ull;

uint64_t hash_stages_digest(const std::map<uint64_t, ShaderOverride>& stages, bool external_only) {
    uint64_t digest = kEffectiveDigestSeed;
    bool any = false;
    for (const auto& [hash, stage] : stages) {
        if (!stage.digest || (external_only && stage.builtin))
            continue;
        const uint64_t rec[2] = {hash, stage.digest};
        digest = fnv1a_bytes(rec, sizeof rec, digest ^ 0x9e3779b97f4a7c15ull);
        any = true;
    }
    return any ? (digest ? digest : 1) : 0;
}

uint64_t toc_external_digest(std::span<const PackEntry> toc) {
    uint64_t digest = kEffectiveDigestSeed;
    for (const PackEntry& e : toc) {
        const uint64_t rec[2] = {e.hash, e.digest};
        digest = fnv1a_bytes(rec, sizeof rec, digest ^ 0x9e3779b97f4a7c15ull);
    }
    return toc.empty() ? 0 : (digest ? digest : 1);
}

struct OwnedFd {
    os::Fd fd = os::kNoFd;
    explicit OwnedFd(os::Fd f) noexcept : fd(f) {}
    ~OwnedFd() {
        if (fd != os::kNoFd)
            os::close(fd);
    }
    OwnedFd(const OwnedFd&) = delete;
    OwnedFd& operator=(const OwnedFd&) = delete;
    os::Fd release() noexcept {
        os::Fd out = fd;
        fd = os::kNoFd;
        return out;
    }
};

uint64_t pack_meta_digest_raw(const PackHeader& header, const void* toc_data, size_t toc_bytes) {
    PackHeader h = header;
    h.meta_digest = 0;
    return fnv1a_bytes(toc_data, toc_bytes, fnv1a_bytes(&h, sizeof h, kPackMetaSeed));
}

// Why `blob` cannot be one of an entry's payloads (null when it can). Payloads lie between the header and the table.
const char* blob_problem(const PackBlob& b, uint64_t payload_end, uint32_t max_usize, bool spirv) {
    if (b.usize == 0)
        return b.zsize == 0 && b.offset == 0 ? nullptr : "absent payload with bytes";
    if (b.usize > max_usize)
        return "payload exceeds its size limit";
    if (spirv && (b.usize < 20 || b.usize % 4 != 0))
        return "SPIR-V payload size < 20 bytes or not a multiple of 4";
    if (b.zsize == 0 || b.zsize > ZSTD_compressBound(b.usize))
        return "compressed size impossible for its payload";
    if (b.offset < sizeof(PackHeader) || b.offset > payload_end || b.zsize > payload_end - b.offset)
        return "payload out of bounds";
    return nullptr;
}

// Opens `path` and validates its header and table of contents; reads no payload.
std::shared_ptr<const ShaderOverridePack> open_pack(const std::filesystem::path& path, std::string& error) {
    OwnedFd fd(os::open_read(path));
    if (fd.fd == os::kNoFd) {
        error = "cannot open (os error " + std::to_string(os::file_error()) + ")";
        return nullptr;
    }
    auto fail = [&](std::string why) -> std::shared_ptr<const ShaderOverridePack> {
        error = std::move(why);
        return nullptr;
    };
    const int64_t size = os::file_size(fd.fd);
    PackHeader h{};
    if (size < int64_t(sizeof h) || !read_exact(fd.fd, &h, sizeof h, 0))
        return fail("truncated header");
    if (std::memcmp(h.magic, kPackMagic, sizeof h.magic) != 0)
        return fail("bad magic");
    if (h.version != kPackVersionV1 && h.version != kPackVersionV2)
        return fail("unsupported version " + std::to_string(h.version));
    if (h.reserved[0] || h.reserved[1])
        return fail("reserved header fields set");
    const size_t entry_stride = (h.version == kPackVersionV1) ? sizeof(PackEntryV1) : sizeof(PackEntry);
    if (h.entry_count > kMaxPackEntries || h.toc_bytes != uint64_t(h.entry_count) * entry_stride)
        return fail("table of contents size disagrees with its entry count");
    if (h.toc_offset < sizeof h || h.toc_offset > uint64_t(size) || uint64_t(size) - h.toc_offset != h.toc_bytes)
        return fail("table of contents is not the file's tail (truncated or extended)");
    std::vector<PackEntry> toc(h.entry_count);
    if (h.version == kPackVersionV1) {
        std::vector<PackEntryV1> toc_v1(h.entry_count);
        if (!read_exact(fd.fd, toc_v1.data(), h.toc_bytes, h.toc_offset))
            return fail("short read of the table of contents");
        if (pack_meta_digest_raw(h, toc_v1.data(), size_t(h.toc_bytes)) != h.meta_digest)
            return fail("header and table of contents do not match their digest");
        for (size_t i = 0; i < toc_v1.size(); ++i) {
            const PackEntryV1& v1 = toc_v1[i];
            PackEntry& e = toc[i];
            e.hash = v1.hash;
            e.digest = v1.digest;
            e.batched_digest = v1.batched_digest;
            e.spirv = v1.spirv;
            e.desc = v1.desc;
            e.batched = v1.batched;
        }
    } else {
        if (!read_exact(fd.fd, toc.data(), h.toc_bytes, h.toc_offset))
            return fail("short read of the table of contents");
        if (pack_meta_digest_raw(h, toc.data(), size_t(h.toc_bytes)) != h.meta_digest)
            return fail("header and table of contents do not match their digest");
    }
    if ((h.external_digest == 0) != toc.empty())
        return fail("external digest disagrees with the entry count");
    for (size_t i = 0; i < toc.size(); ++i) {
        const PackEntry& e = toc[i];
        const std::string at = "entry " + hex16_for_hash(e.hash) + ": ";
        if (i && e.hash <= toc[i - 1].hash)
            return fail(at + "hashes not strictly ascending");
        if (!e.digest)
            return fail(at + "zero digest");
        if (e.spirv.usize == 0)
            return fail(at + "no SPIR-V payload");
        if ((e.batched.usize == 0) != (e.batched_digest == 0))
            return fail(at + "batched payload and batched digest disagree");
        if (e.batched.usize == 0 && (e.batched_desc.usize != 0 || e.batched_family_id != 0 ||
                                     e.batched_variant_id != 0 || e.batched_flags != 0))
            return fail(at + "batched metadata set without batched payload");
        if (const char* p = blob_problem(e.spirv, h.toc_offset, kMaxSpirvBytes, true))
            return fail(at + ".spv " + p);
        if (const char* p = blob_problem(e.desc, h.toc_offset, kMaxDescBytes, false))
            return fail(at + ".desc " + p);
        if (const char* p = blob_problem(e.batched, h.toc_offset, kMaxSpirvBytes, true))
            return fail(at + ".batched.spv " + p);
        if (const char* p = blob_problem(e.batched_desc, h.toc_offset, kMaxDescBytes, false))
            return fail(at + ".batched.desc " + p);
    }
    if (toc_external_digest(toc) != h.external_digest)
        return fail("header external digest disagrees with table of contents");
    return std::make_shared<const ShaderOverridePack>(path, fd.release(), h.external_digest, std::move(toc));
}

// Adds every entry of the pack at `path` to `out` (replacing built-ins of the same hash whole); records why when the
// pack is refused.
std::shared_ptr<const ShaderOverridePack> add_pack(ShaderOverrides& out, const std::filesystem::path& path) {
    std::string error;
    std::shared_ptr<const ShaderOverridePack> pack = open_pack(path, error);
    if (!pack) {
        out.error = path.string() + ": " + error;
        return nullptr;
    }
    const std::string base = path.string() + "#";
    const auto& entries = pack->entries();
    for (uint32_t i = 0; i < entries.size(); ++i) {
        const PackEntry& e = entries[i];
        ShaderOverride stage{};
        stage.path = base + hex16_for_hash(e.hash) + ".spv";
        stage.digest = e.digest;
        if (e.batched_digest) {
            stage.batched_path = base + hex16_for_hash(e.hash) + ".batched.spv";
            stage.batched_digest = e.batched_digest;
            stage.batched_family_id = e.batched_family_id;
            stage.batched_variant_id = e.batched_variant_id;
            stage.batched_flags = e.batched_flags;
        }
        stage.pack = pack;
        stage.pack_entry = i;
        stage.spirv_id = pack_spirv_blob_id(pack->external_digest(), e.spirv);
        stage.spirv_usize = e.spirv.usize;
        out.stages[e.hash] = std::move(stage);
    }
    return pack;
}

} // namespace

bool ShaderOverride::load(bool batched, ShaderOverridePayload& out, std::string& why) const {
    out = {};
    why.clear();
    if (!(batched ? batched_digest : digest)) {
        why = batched ? batched_error : error;
        if (why.empty())
            why = batched ? "no .batched.spv variant" : "no valid SPIR-V";
        return false;
    }
    if (!pack) {
        out.spirv = batched ? batched_spirv : spirv;
        out.description = (batched && !batched_description.empty()) ? batched_description : description;
        return true;
    }
    const PackEntry& e = pack->entries()[pack_entry];
    if (batched) {
        const PackBlob& desc_blob = e.batched_desc.usize ? e.batched_desc : e.desc;
        if (!read_pack_words(*pack, e.batched, out.spirv, why) ||
            !read_pack_text(*pack, desc_blob, out.description, why))
            return false;
        if (hash_batched_override(hex16_for_hash(e.hash) + ".batched.spv", out.spirv, out.description,
                                  e.batched_family_id, e.batched_variant_id, e.batched_flags,
                                  e.batched_desc.usize != 0) != batched_digest) {
            why = "packed bytes do not match their digest";
            return false;
        }
        return true;
    }
    if (!read_pack_words(*pack, e.spirv, out.spirv, why) || !read_pack_text(*pack, e.desc, out.description, why))
        return false;
    // Avoid decompressing `e.batched` when `batched == false`. When no batched variant exists, verify the exact full
    // stage digest directly; when a batched variant exists, the Zstd frame checksum + exact `usize` + SPIR-V magic +
    // TOC `meta_digest` already validate `e.spirv` and `e.desc`.
    if (e.batched.usize == 0) {
        const StageView view{out.spirv, out.description, {}, {}, 0, 0, 0};
        if (stage_digest(e.hash, view) != digest) {
            why = "packed bytes do not match their digest";
            return false;
        }
    }
    return true;
}

ShaderOverrides load_builtin_shader_overrides() {
    ShaderOverrides out;
    for (const BuiltinShaderOverrideData& b : kBuiltinShaderOverrides) {
        ShaderOverride stage{};
        stage.builtin = true;
        stage.path = "builtin:" + std::string(b.name);
        const uint32_t* const spv_begin = g_builtin_shader_overrides_blob + b.spirv_word_offset;
        stage.spirv.assign(spv_begin, spv_begin + b.spirv_word_count);
        stage.description.assign(b.description.begin(), b.description.end());
        const std::string hex = hex16_for_hash(b.hash);
        if (b.batched_word_count != 0) {
            stage.batched_path = stage.path + " [batched]";
            const uint32_t* const batched_begin = g_builtin_shader_overrides_blob + b.batched_word_offset;
            stage.batched_spirv.assign(batched_begin, batched_begin + b.batched_word_count);
            stage.batched_digest = hash_batched_override(hex + ".batched.spv", stage.batched_spirv, stage.description);
        }
        stage.digest = stage_digest(b.hash, view_of(stage));
        stage.spirv_id = hash_spirv_content_id(stage.spirv);
        stage.spirv_usize = uint32_t(stage.spirv.size() * sizeof(uint32_t));
        out.stages.emplace(b.hash, std::move(stage));
    }
    out.builtin_digest = hash_stages_digest(out.stages, /*external_only=*/false);
    out.external_digest = 0;
    out.enabled = !out.stages.empty();
    out.scoped = true;
    return out;
}

static ShaderOverrides load_all_shader_overrides(std::string_view dir, bool ignore_pack) {
    namespace fs = std::filesystem;
    ShaderOverrides out = load_builtin_shader_overrides();
    if (dir.empty())
        return out;
    out.enabled = true;
    const fs::path root{std::string(dir)};
    std::error_code ec;
    if (root.extension() == ".pak" && fs::is_regular_file(root, ec)) {
        const auto pack = add_pack(out, root);
        out.external_digest = pack ? pack->external_digest() : 0;
        out.scoped = pack != nullptr;
        return out;
    }
    fs::directory_iterator it(root, ec), end;
    if (ec) {
        out.scoped = false; // Unreadable external directory: wildcard diagnostics while keeping built-ins.
        return out;
    }
    std::shared_ptr<const ShaderOverridePack> pack;
    if (!ignore_pack) {
        std::error_code pak_ec;
        if (fs::is_regular_file(root / kPackName, pak_ec))
            pack = add_pack(out, root / kPackName);
        else if (fs::exists(root / kPackName, pak_ec))
            out.error = (root / kPackName).string() + ": not a regular file";
    }
    std::vector<std::pair<uint64_t, fs::path>> loose_files;
    for (; it != end; it.increment(ec)) {
        if (ec)
            break;
        const auto& entry = *it;
        std::error_code entry_ec;
        if (!entry.is_regular_file(entry_ec) || entry_ec)
            continue;
        const std::string name = entry.path().filename().string();
        if (!is_hex16_spv_filename(name))
            continue;
        uint64_t hash = 0;
        std::from_chars(name.data(), name.data() + 16, hash, 16);
        loose_files.emplace_back(hash, entry.path());
    }
    auto load_one_loose = [](uint64_t hash, const fs::path& spv_path) -> ShaderOverride {
        const std::string name = spv_path.filename().string();
        // Atomic per-hash replacement: never mix external .spv with built-in or packed .batched.spv or .desc.
        ShaderOverride stage{};
        stage.builtin = false;
        stage.path = spv_path.string();
        if (!read_valid_spirv_file(stage.path, stage.spirv, stage.error))
            return stage;
        auto desc = spv_path;
        desc.replace_extension(".desc");
        if (!read_optional_text_file(desc.string(), stage.description, stage.desc_error))
            stage.description.clear();
        const std::string batched_name = name.substr(0, 16) + ".batched.spv";
        const auto batched_path = spv_path.parent_path() / batched_name;
        stage.batched_path = batched_path.string();
        if (read_valid_spirv_file(stage.batched_path, stage.batched_spirv, stage.batched_error)) {
            const auto batched_desc_path = spv_path.parent_path() / (name.substr(0, 16) + ".batched.desc");
            std::string bdesc_err;
            if (!read_optional_text_file(batched_desc_path.string(), stage.batched_description, bdesc_err)) {
                stage.batched_description.clear();
                if (!bdesc_err.empty()) {
                    stage.batched_spirv.clear();
                    stage.batched_error = bdesc_err;
                }
            }
            if (stage.batched_error.empty()) {
                const auto batched_meta_path = spv_path.parent_path() / (name.substr(0, 16) + ".batched.meta");
                std::string bmeta_text, bmeta_err;
                if (read_optional_text_file(batched_meta_path.string(), bmeta_text, bmeta_err)) {
                    if (!parse_batched_meta_text(bmeta_text, stage.batched_family_id, stage.batched_variant_id,
                                                 stage.batched_flags, bmeta_err)) {
                        stage.batched_spirv.clear();
                        stage.batched_description.clear();
                        stage.batched_family_id = 0;
                        stage.batched_variant_id = 0;
                        stage.batched_flags = 0;
                        stage.batched_error = bmeta_err;
                    }
                } else if (!bmeta_err.empty()) {
                    stage.batched_spirv.clear();
                    stage.batched_description.clear();
                    stage.batched_error = bmeta_err;
                }
            }
            if (stage.batched_error.empty()) {
                const std::string_view eff_desc = !stage.batched_description.empty()
                                                      ? std::string_view(stage.batched_description)
                                                      : stage.description;
                stage.batched_digest = hash_batched_override(batched_name, stage.batched_spirv, eff_desc,
                                                             stage.batched_family_id, stage.batched_variant_id,
                                                             stage.batched_flags, !stage.batched_description.empty());
            }
        } else if (stage.batched_error.empty()) {
            stage.batched_path.clear();
        }
        stage.digest = stage_digest(hash, view_of(stage));
        stage.spirv_id = hash_spirv_content_id(stage.spirv);
        stage.spirv_usize = uint32_t(stage.spirv.size() * sizeof(uint32_t));
        return stage;
    };
    if (loose_files.size() < 64) {
        for (const auto& [hash, spv_path] : loose_files)
            out.stages[hash] = load_one_loose(hash, spv_path);
    } else {
        std::vector<ShaderOverride> loaded(loose_files.size());
        std::atomic<size_t> next{0};
        const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
        const unsigned n_threads = std::clamp<unsigned>(hw, 1u, std::min<unsigned>(16u, unsigned(loose_files.size())));
        auto worker = [&] {
            for (size_t i; (i = next.fetch_add(1)) < loose_files.size();)
                loaded[i] = load_one_loose(loose_files[i].first, loose_files[i].second);
        };
        std::vector<std::thread> pool;
        pool.reserve(n_threads - 1);
        for (unsigned t = 1; t < n_threads; ++t)
            pool.emplace_back(worker);
        worker();
        for (std::thread& t : pool)
            t.join();
        for (size_t i = 0; i < loose_files.size(); ++i)
            out.stages[loose_files[i].first] = std::move(loaded[i]);
    }
    out.external_digest = hash_stages_digest(out.stages, /*external_only=*/true);
    out.scoped = !ec && out.error.empty();
    return out;
}

bool overlay_shader_override_manifest(ShaderOverrides& overrides, const std::filesystem::path& manifest_tsv,
                                      const std::filesystem::path& desc_blob_path, unsigned threads,
                                      std::string& error) {
    std::string desc_blob;
    if (!desc_blob_path.empty()) {
        std::ifstream bf(desc_blob_path, std::ios::binary | std::ios::ate);
        if (!bf) {
            error = desc_blob_path.string() + ": cannot open desc blob";
            return false;
        }
        const std::streamoff sz = bf.tellg();
        if (sz < 0) {
            error = desc_blob_path.string() + ": cannot size desc blob";
            return false;
        }
        if (sz > 0) {
            desc_blob.resize(static_cast<size_t>(sz));
            bf.seekg(0);
            if (!bf.read(desc_blob.data(), sz)) {
                error = desc_blob_path.string() + ": short read of desc blob";
                return false;
            }
        }
    }
    struct ManifestRow {
        uint64_t hash = 0;
        size_t spv_idx = 0;
        size_t batched_idx = SIZE_MAX;
        size_t desc_off = 0;
        size_t desc_len = 0;
        size_t batched_desc_off = 0;
        size_t batched_desc_len = 0;
        uint64_t batched_family_id = 0;
        uint32_t batched_variant_id = 0;
        uint32_t batched_flags = 0;
    };
    std::vector<std::string> unique_spv_paths;
    std::unordered_map<std::string, size_t> spv_path_ids;
    auto intern_spv = [&](const std::string& p) -> size_t {
        auto [it, inserted] = spv_path_ids.emplace(p, unique_spv_paths.size());
        if (inserted)
            unique_spv_paths.push_back(p);
        return it->second;
    };

    auto parse_desc_span = [&](std::string_view span, size_t& out_off, size_t& out_len) -> bool {
        if (span.empty())
            return true;
        const size_t colon = span.find(':');
        if (colon == std::string_view::npos) {
            error = manifest_tsv.string() + ": invalid desc span";
            return false;
        }
        const auto [p1, e1] = std::from_chars(span.data(), span.data() + colon, out_off);
        const auto [p2, e2] = std::from_chars(span.data() + colon + 1, span.data() + span.size(), out_len);
        if (e1 != std::errc{} || p1 != span.data() + colon || e2 != std::errc{} || p2 != span.data() + span.size() ||
            out_len > kMaxDescBytes || out_off > desc_blob.size() || out_len > desc_blob.size() - out_off) {
            error = manifest_tsv.string() + ": desc span out of bounds";
            return false;
        }
        return true;
    };

    std::ifstream in(manifest_tsv);
    if (!in) {
        error = manifest_tsv.string() + ": cannot open manifest";
        return false;
    }
    std::vector<ManifestRow> rows;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (line.empty())
            continue;
        std::vector<std::string_view> cols;
        size_t pos = 0;
        while (true) {
            const size_t tab = line.find('\t', pos);
            if (tab == std::string::npos) {
                cols.emplace_back(line.data() + pos, line.size() - pos);
                break;
            }
            cols.emplace_back(line.data() + pos, tab - pos);
            pos = tab + 1;
        }
        if ((cols.size() != 4 && cols.size() != 7) || cols[0].size() != 16) {
            error = manifest_tsv.string() + ": malformed manifest row";
            return false;
        }
        ManifestRow r{};
        const auto [ptr, ec] = std::from_chars(cols[0].data(), cols[0].data() + 16, r.hash, 16);
        if (ec != std::errc{} || ptr != cols[0].data() + 16) {
            error = manifest_tsv.string() + ": invalid stage hash";
            return false;
        }
        const std::string spv_p(cols[1]);
        const std::string bat_p(cols[2]);
        if (spv_p.empty()) {
            error = manifest_tsv.string() + ": missing spv path";
            return false;
        }
        r.spv_idx = intern_spv(spv_p);
        if (!bat_p.empty())
            r.batched_idx = intern_spv(bat_p);
        if (!parse_desc_span(cols[3], r.desc_off, r.desc_len))
            return false;
        if (cols.size() == 7) {
            if (!parse_desc_span(cols[4], r.batched_desc_off, r.batched_desc_len))
                return false;
            if (!cols[5].empty()) {
                if (cols[5].size() != 16) {
                    error = manifest_tsv.string() + ": invalid batched family hex";
                    return false;
                }
                const auto [fp, fec] = std::from_chars(cols[5].data(), cols[5].data() + 16, r.batched_family_id, 16);
                if (fec != std::errc{} || fp != cols[5].data() + 16) {
                    error = manifest_tsv.string() + ": invalid batched family hex";
                    return false;
                }
            }
            if (!cols[6].empty()) {
                const size_t colon = cols[6].find(':');
                if (colon == std::string_view::npos) {
                    error = manifest_tsv.string() + ": invalid batched variant:flags";
                    return false;
                }
                const auto [vp, vec] = std::from_chars(cols[6].data(), cols[6].data() + colon, r.batched_variant_id);
                const auto [flp, flec] =
                    std::from_chars(cols[6].data() + colon + 1, cols[6].data() + cols[6].size(), r.batched_flags);
                if (vec != std::errc{} || vp != cols[6].data() + colon || flec != std::errc{} ||
                    flp != cols[6].data() + cols[6].size()) {
                    error = manifest_tsv.string() + ": invalid batched variant:flags";
                    return false;
                }
            }
            if (r.batched_idx == SIZE_MAX && (r.batched_desc_len != 0 || r.batched_family_id != 0 ||
                                              r.batched_variant_id != 0 || r.batched_flags != 0)) {
                error = manifest_tsv.string() + ": batched metadata set without batched spv";
                return false;
            }
        }
        rows.push_back(r);
    }

    // Load each unique SPIR-V file once in parallel.
    std::vector<std::vector<uint32_t>> spv_blobs(unique_spv_paths.size());
    std::vector<std::string> spv_errs(unique_spv_paths.size());
    std::atomic<size_t> next_spv{0};
    std::atomic<bool> failed{false};
    const unsigned n_threads =
        std::clamp<unsigned>(threads, 1u, std::max<unsigned>(1u, unsigned(unique_spv_paths.size())));
    auto read_worker = [&] {
        for (size_t i;
             !failed.load(std::memory_order_relaxed) && (i = next_spv.fetch_add(1)) < unique_spv_paths.size();) {
            std::string err;
            if (!read_valid_spirv_file(unique_spv_paths[i], spv_blobs[i], err)) {
                spv_errs[i] = unique_spv_paths[i] + ": " + (err.empty() ? "not found" : err);
                failed = true;
            }
        }
    };
    {
        std::vector<std::thread> pool;
        pool.reserve(n_threads - 1);
        for (unsigned t = 1; t < n_threads; ++t)
            pool.emplace_back(read_worker);
        read_worker();
        for (std::thread& t : pool)
            t.join();
    }
    for (const std::string& e : spv_errs) {
        if (!e.empty()) {
            error = e;
            return false;
        }
    }

    // Populate ShaderOverride entries and compute exact stage/batched digests in parallel.
    std::vector<ShaderOverride> built(rows.size());
    std::atomic<size_t> next_row{0};
    const unsigned row_threads = std::clamp<unsigned>(threads, 1u, std::max<unsigned>(1u, unsigned(rows.size())));
    auto build_worker = [&] {
        for (size_t i; (i = next_row.fetch_add(1)) < rows.size();) {
            const ManifestRow& r = rows[i];
            ShaderOverride s{};
            s.builtin = false;
            s.path = unique_spv_paths[r.spv_idx];
            s.spirv = spv_blobs[r.spv_idx];
            if (r.desc_len > 0)
                s.description.assign(desc_blob.data() + r.desc_off, r.desc_len);
            if (r.batched_idx != SIZE_MAX) {
                s.batched_path = unique_spv_paths[r.batched_idx];
                s.batched_spirv = spv_blobs[r.batched_idx];
                if (r.batched_desc_len > 0)
                    s.batched_description.assign(desc_blob.data() + r.batched_desc_off, r.batched_desc_len);
                s.batched_family_id = r.batched_family_id;
                s.batched_variant_id = r.batched_variant_id;
                s.batched_flags = r.batched_flags;
                const std::string_view eff_desc =
                    !s.batched_description.empty() ? std::string_view(s.batched_description) : s.description;
                s.batched_digest = hash_batched_override(hex16_for_hash(r.hash) + ".batched.spv", s.batched_spirv,
                                                         eff_desc, s.batched_family_id, s.batched_variant_id,
                                                         s.batched_flags, !s.batched_description.empty());
            }
            s.digest = stage_digest(r.hash, view_of(s));
            s.spirv_id = hash_spirv_content_id(s.spirv);
            s.spirv_usize = uint32_t(s.spirv.size() * sizeof(uint32_t));
            built[i] = std::move(s);
        }
    };
    {
        std::vector<std::thread> pool;
        pool.reserve(row_threads - 1);
        for (unsigned t = 1; t < row_threads; ++t)
            pool.emplace_back(build_worker);
        build_worker();
        for (std::thread& t : pool)
            t.join();
    }
    for (size_t i = 0; i < rows.size(); ++i)
        overrides.stages[rows[i].hash] = std::move(built[i]);
    overrides.enabled = true;
    overrides.scoped = overrides.error.empty();
    overrides.external_digest = hash_stages_digest(overrides.stages, /*external_only=*/true);
    return overrides.scoped;
}

bool write_shader_override_pack(const ShaderOverrides& overrides, const std::filesystem::path& path, unsigned threads,
                                int level, std::string& error) {
    StageList items;
    for (const auto& [hash, stage] : overrides.stages) {
        if (stage.builtin)
            continue;
        if (!stage.digest) {
            error = stage.path + ": " + (stage.error.empty() ? "invalid override" : stage.error);
            return false;
        }
        if (!stage.desc_error.empty()) {
            error = stage.path + ": " + stage.desc_error;
            return false;
        }
        if (!stage.batched_error.empty()) {
            error = stage.batched_path + ": " + stage.batched_error;
            return false;
        }
        items.emplace_back(hash, &stage);
    }
    if (items.size() > kMaxPackEntries) {
        error = "too many overrides for one pack";
        return false;
    }

    struct Compressed {
        std::array<std::vector<uint8_t>, 4> frames; // .spv, .desc, .batched.spv, .batched.desc
        std::array<uint32_t, 4> usize{};
        std::string error;
    };
    bool need_v2 = false;
    for (const auto& [hash, sp] : items) {
        const ShaderOverride& s = *sp;
        if (s.batched_family_id || s.batched_variant_id || s.batched_flags || !s.batched_description.empty()) {
            need_v2 = true;
            break;
        }
        if (s.pack && s.pack->entries()[s.pack_entry].batched_desc.usize != 0) {
            need_v2 = true;
            break;
        }
    }
    // Deduplicate Zstd compression for loose entries that share identical `.spv` bytes (e.g., variant clones).
    std::vector<size_t> spv_leader(items.size(), SIZE_MAX);
    {
        std::unordered_map<uint64_t, std::vector<size_t>> by_hash;
        by_hash.reserve(items.size());
        for (size_t i = 0; i < items.size(); ++i) {
            const ShaderOverride& s = *items[i].second;
            if (s.pack || s.spirv.empty())
                continue;
            const uint64_t key =
                fnv1a_bytes(s.spirv.data(), s.spirv.size() * 4, 0x7370766465647570ull ^ uint64_t(s.spirv.size()));
            auto& bucket = by_hash[key];
            for (size_t cand : bucket) {
                if (items[cand].second->spirv == s.spirv) {
                    spv_leader[i] = cand;
                    break;
                }
            }
            if (spv_leader[i] == SIZE_MAX)
                bucket.push_back(i);
        }
    }
    std::vector<Compressed> packed(items.size());
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    auto worker = [&] {
        std::unique_ptr<ZSTD_CCtx, CCtxFree> cctx{ZSTD_createCCtx()};
        const bool ctx_ok = cctx && !ZSTD_isError(ZSTD_CCtx_setParameter(cctx.get(), ZSTD_c_compressionLevel, level)) &&
                            !ZSTD_isError(ZSTD_CCtx_setParameter(cctx.get(), ZSTD_c_checksumFlag, 1));
        for (size_t i; !failed.load(std::memory_order_relaxed) && (i = next.fetch_add(1)) < items.size();) {
            Compressed& c = packed[i];
            const ShaderOverride& s = *items[i].second;
            StageBytes storage;
            StageView view;
            if (!ctx_ok) {
                c.error = "cannot create a Zstd compression context";
            } else if (stage_view(s, storage, view, c.error)) {
                if (s.pack) {
                    // `stage_view` just decompressed and verified every blob against its digest: reuse the already
                    // compressed frames verbatim instead of re-running Zstd.
                    const PackEntry& pe = s.pack->entries()[s.pack_entry];
                    const std::array<PackBlob, 4> blobs = {pe.spirv, pe.desc, pe.batched, pe.batched_desc};
                    for (size_t k = 0; k < blobs.size() && c.error.empty(); ++k) {
                        c.usize[k] = blobs[k].usize;
                        if (blobs[k].usize == 0)
                            continue;
                        s.pack->read_raw(blobs[k], c.frames[k], c.error);
                    }
                } else {
                    const std::array<std::span<const std::byte>, 4> raw = {
                        std::as_bytes(view.spirv),
                        std::as_bytes(std::span<const char>(view.description.data(), view.description.size())),
                        std::as_bytes(view.batched),
                        std::as_bytes(
                            std::span<const char>(view.batched_description.data(), view.batched_description.size()))};
                    for (size_t k = 0; k < raw.size() && c.error.empty(); ++k) {
                        c.usize[k] = uint32_t(raw[k].size());
                        if (raw[k].empty())
                            continue;
                        if (k == 0 && spv_leader[i] != SIZE_MAX)
                            continue; // copied from `spv_leader[i]` below
                        c.frames[k].resize(ZSTD_compressBound(raw[k].size()));
                        const size_t n = ZSTD_compress2(cctx.get(), c.frames[k].data(), c.frames[k].size(),
                                                        raw[k].data(), raw[k].size());
                        if (ZSTD_isError(n))
                            c.error = std::string("zstd: ") + ZSTD_getErrorName(n);
                        else
                            c.frames[k].resize(n);
                    }
                }
            }
            if (!c.error.empty()) {
                c.error = s.path + ": " + c.error;
                failed = true;
            }
        }
    };
    const unsigned n_threads = std::clamp<unsigned>(threads, 1, std::max<unsigned>(1, unsigned(items.size())));
    std::vector<std::thread> pool;
    for (unsigned t = 1; t < n_threads; ++t)
        pool.emplace_back(worker);
    worker();
    for (std::thread& t : pool)
        t.join();
    for (const Compressed& c : packed)
        if (!c.error.empty()) {
            error = c.error;
            return false;
        }
    std::FILE* f = std::fopen(path.string().c_str(), "wb");
    if (!f) {
        error = path.string() + ": " + std::strerror(errno);
        return false;
    }
    PackHeader h{};
    bool ok = std::fwrite(&h, sizeof h, 1, f) == 1;
    std::vector<PackEntry> toc(items.size());
    struct WrittenBlob {
        PackBlob blob;
        size_t item_idx;
        size_t slot_k;
    };
    std::unordered_map<uint64_t, std::vector<WrittenBlob>> written_blobs;
    written_blobs.reserve(items.size());
    uint64_t offset = sizeof h;
    for (size_t i = 0; i < items.size() && ok; ++i) {
        const ShaderOverride& s = *items[i].second;
        PackEntry& e = toc[i];
        e.hash = items[i].first;
        e.digest = s.digest;
        e.batched_digest = s.batched_digest;
        e.batched_family_id = s.batched_family_id;
        e.batched_variant_id = s.batched_variant_id;
        e.batched_flags = s.batched_flags;
        PackBlob* blobs[4] = {&e.spirv, &e.desc, &e.batched, &e.batched_desc};
        for (size_t k = 0; k < 4 && ok; ++k) {
            if (k == 0 && spv_leader[i] != SIZE_MAX) {
                // Share the leader's PackBlob offset directly (identical uncompressed & compressed SPIR-V payload).
                e.spirv = toc[spv_leader[i]].spirv;
                continue;
            }
            const std::vector<uint8_t>& frame = packed[i].frames[k];
            if (frame.empty())
                continue;
            if (k == 0 || k == 2 || k == 3) {
                const uint64_t fhash =
                    fnv1a_bytes(frame.data(), frame.size(), uint64_t(packed[i].usize[k]) ^ 0x626c6f6264656475ull);
                auto& bucket = written_blobs[fhash];
                bool shared = false;
                for (const WrittenBlob& w : bucket) {
                    if (w.blob.usize == packed[i].usize[k] && packed[w.item_idx].frames[w.slot_k] == frame) {
                        *blobs[k] = w.blob;
                        shared = true;
                        break;
                    }
                }
                if (shared)
                    continue;
                *blobs[k] = {offset, uint32_t(frame.size()), packed[i].usize[k]};
                ok = std::fwrite(frame.data(), 1, frame.size(), f) == frame.size();
                offset += frame.size();
                bucket.push_back({*blobs[k], i, k});
                continue;
            }
            *blobs[k] = {offset, uint32_t(frame.size()), packed[i].usize[k]};
            ok = std::fwrite(frame.data(), 1, frame.size(), f) == frame.size();
            offset += frame.size();
        }
    }
    std::memcpy(h.magic, kPackMagic, sizeof h.magic);
    h.version = need_v2 ? kPackVersionV2 : kPackVersionV1;
    h.entry_count = uint32_t(toc.size());
    h.toc_offset = offset;
    h.external_digest = toc_external_digest(toc);
    if (!need_v2) {
        std::vector<PackEntryV1> toc_v1(toc.size());
        for (size_t i = 0; i < toc.size(); ++i) {
            toc_v1[i].hash = toc[i].hash;
            toc_v1[i].digest = toc[i].digest;
            toc_v1[i].batched_digest = toc[i].batched_digest;
            toc_v1[i].spirv = toc[i].spirv;
            toc_v1[i].desc = toc[i].desc;
            toc_v1[i].batched = toc[i].batched;
        }
        h.toc_bytes = toc_v1.size() * sizeof(PackEntryV1);
        h.meta_digest = pack_meta_digest_raw(h, toc_v1.data(), size_t(h.toc_bytes));
        ok = ok && std::fwrite(toc_v1.data(), sizeof(PackEntryV1), toc_v1.size(), f) == toc_v1.size() &&
             std::fseek(f, 0, SEEK_SET) == 0 && std::fwrite(&h, sizeof h, 1, f) == 1 && std::fflush(f) == 0;
    } else {
        h.toc_bytes = toc.size() * sizeof(PackEntry);
        h.meta_digest = pack_meta_digest_raw(h, toc.data(), size_t(h.toc_bytes));
        ok = ok && std::fwrite(toc.data(), sizeof(PackEntry), toc.size(), f) == toc.size() &&
             std::fseek(f, 0, SEEK_SET) == 0 && std::fwrite(&h, sizeof h, 1, f) == 1 && std::fflush(f) == 0;
    }
    ok = std::fclose(f) == 0 && ok;
    if (!ok)
        error = path.string() + ": write failed";
    return ok;
}

void ShaderOverrides::apply(DiagConfig& diag) const {
    diag.shader_override = enabled;
    diag.shader_override_scoped = scoped;
    diag.shader_override_digests.clear();
    diag.shader_override_digests.reserve(stages.size());
    diag.shader_batched_override_digests.clear();
    diag.shader_batched_families.clear();
    diag.shader_override_schedule.clear();
    diag.shader_override_schedule.reserve(stages.size());
    for (const auto& [hash, stage] : stages) {
        diag.shader_override_digests.emplace_back(hash, stage.digest);
        if (stage.batched_digest) {
            diag.shader_batched_override_digests.emplace_back(hash, stage.batched_digest);
            if (stage.batched_family_id)
                diag.shader_batched_families.push_back(
                    {hash, stage.batched_family_id, stage.batched_variant_id, stage.batched_flags});
        }
        if (stage.digest && (stage.spirv_id || stage.spirv_usize))
            diag.shader_override_schedule.push_back({hash, stage.spirv_id, stage.spirv_usize});
    }
}

OverrideScheduleHint ShaderOverrides::override_schedule_hint(uint64_t hash) const noexcept {
    const auto it = stages.find(hash);
    if (it == stages.end() || !it->second.digest)
        return {};
    return {it->second.spirv_id, it->second.spirv_usize};
}

// Custom shaders from a folder or pack that vkx's own translation draws right and they do not; a folder that has them
// still gets the rest. Car glass (pixel and vertex stage of one draw): the custom pair leaves the windscreen without its
// reflection, the translation adds it (frame captures of 2026-12-11, the same draw both ways).
constexpr uint64_t kSkippedCustomShaders[] = {
    0xed8597baadeba26cull,
    0x5eb35d75c2e99103ull,
};

// Keep graphics stages together: a linked raster pipeline cannot mix root-view ABIs.
// A file name is only a hash. Inspect OpEntryPoint, including lazy packed entries, before
// computing the provider key, scheduling hints and per-stage cache identities.
static bool compute_entry(const ShaderOverride& stage) {
    ShaderOverridePayload payload;
    std::string why;
    if (stage.pack && !stage.load(false, payload, why))
        return false;
    const auto& words = stage.pack ? payload.spirv : stage.spirv;
    if (words.size() < 5 || words[0] != 0x07230203u)
        return false;
    bool compute = false;
    for (size_t i = 5; i < words.size();) {
        const uint32_t size = words[i] >> 16, op = words[i] & 0xffffu;
        if (!size || size > words.size() - i)
            return false;
        if (op == 15) { // OpEntryPoint
            if (size < 4 || words[i + 1] != 5) // GLCompute
                return false;
            compute = true;
        }
        if (op == 54) // OpFunction: all entry points have been declared
            break;
        i += size;
    }
    return compute;
}

ShaderOverrides load_shader_overrides(std::string_view dir, bool ignore_pack, bool compute_only) {
    ShaderOverrides out = load_all_shader_overrides(dir, ignore_pack);
    bool dropped = false;
    for (const uint64_t hash : kSkippedCustomShaders) {
        const auto it = out.stages.find(hash);
        if (it != out.stages.end() && !it->second.builtin) {
            out.stages.erase(it);
            dropped = true;
        }
    }
    if (compute_only) {
        const auto removed = std::erase_if(out.stages, [](const auto& pair) {
            return !pair.second.builtin && !compute_entry(pair.second);
        });
        dropped |= removed != 0;
    }
    if (dropped)
        out.external_digest = hash_stages_digest(out.stages, /*external_only=*/true);
    return out;
}

void populate_shader_override_hashes(DiagConfig& diag, std::string_view dir) {
    load_shader_overrides(dir).apply(diag);
}

} // namespace host::gfx
