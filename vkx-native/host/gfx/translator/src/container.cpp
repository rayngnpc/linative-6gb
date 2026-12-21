#include "container.h"

#include <algorithm>
#include <cstring>
#include <zlib.h>

namespace xlat {

namespace {

uint32_t u32(const uint8_t* p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

uint64_t u64(const uint8_t* p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

constexpr uint32_t kCodeEnd = 0xbf9f0000; // s_code_end

bool fail(std::string& why, const char* what) {
    why = what;
    return false;
}

uint64_t fnv1a(std::span<const uint8_t> b) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (const uint8_t x : b)
        h = (h ^ x) * 0x100000001b3ull;
    return h;
}

// A fix applies to the program a record names (its runtime hash) and only when the trimmed code is the one the record
// describes, word for word where it changes. The records are data outside the digest (code_patches/code_patch_table.h):
// this matcher is what keeps them sound, so it stays here, inside it.
bool code_matches(std::span<const uint8_t> code, const CodePatch& p, uint64_t code_fnv) {
    if (code.size() != p.len || code_fnv != p.fnv || p.from.size() != p.to.size() ||
        p.at + 4 * size_t(p.to.size()) > code.size())
        return false;
    for (size_t k = 0; k < p.from.size(); k++)
        if (u32(code.data() + p.at + 4 * k) != p.from[k])
            return false;
    return true;
}

} // namespace

std::span<const CodePatch> code_patches() { return vkx_code_patches::records(); }

uint64_t program_hash(std::span<const uint8_t> container) {
    uint64_t h = 14695981039346656037ull; // hash_shader_bytes (desc/pipeline_desc.cpp): FNV-1a 64, then the length
    for (const uint8_t x : container)
        h = (h ^ x) * 1099511628211ull;
    h ^= uint64_t(container.size());
    return h * 1099511628211ull;
}

bool apply_code_patch(std::span<uint8_t> code, const CodePatch& p, uint64_t program) {
    if (program != p.program || code.size() != p.len || !code_matches(code, p, fnv1a(code)))
        return false;
    memcpy(code.data() + p.at, p.to.data(), 4 * p.to.size());
    return true;
}

uint32_t dxbc_size(std::span<const uint8_t> b) {
    if (b.size() < 32 || memcmp(b.data(), "DXBC", 4) != 0)
        return 0;
    return u32(b.data() + 24);
}

bool parse_container(std::span<const uint8_t> dxbc, Container& out, std::string& why) {
    out.dxbc = dxbc;
    out.parts.clear();
    out.inflated.clear();
    out.fssm.clear();
    const uint8_t* d = dxbc.data();
    const size_t n = dxbc.size();
    if (n < 32 || memcmp(d, "DXBC", 4) != 0)
        return fail(why, "not a DXBC container");
    const uint32_t count = u32(d + 28);
    if (32 + size_t(count) * 4 > n)
        return fail(why, "DXBC part table runs past the container");
    for (uint32_t k = 0; k < count; k++) {
        const uint32_t off = u32(d + 32 + 4 * k);
        if (size_t(off) + 8 > n)
            return fail(why, "DXBC part header runs past the container");
        const uint32_t size = u32(d + off + 4);
        if (size_t(off) + 8 + size > n)
            return fail(why, "DXBC part runs past the container");
        out.parts.push_back({u32(d + off), dxbc.subspan(off + 8, size)});
    }
    std::span<const uint8_t> dxil = out.part(fourcc("DXIL"));
    if (dxil.size() < 4)
        return fail(why, "no DXIL part");
    out.dxil_version = u32(dxil.data());
    // The XDAT directory: 'XDAT', u32 count, u32, then {u32 tag, u32 offset, u32 size} records.
    size_t at = 0;
    for (; at + 4 <= dxil.size(); at++)
        if (memcmp(dxil.data() + at, "XDAT", 4) == 0)
            break;
    if (at + 12 > dxil.size())
        return fail(why, "DXIL part has no XDAT directory");
    const uint32_t entries = u32(dxil.data() + at + 4);
    if (at + 12 + size_t(entries) * 12 > dxil.size())
        return fail(why, "XDAT directory runs past the DXIL part");
    for (uint32_t k = 0; k < entries; k++) {
        const uint8_t* e = dxil.data() + at + 12 + 12 * k;
        const uint32_t tag = u32(e), off = u32(e + 4), size = u32(e + 8);
        if (tag != 0x0d)
            continue;
        if (size_t(off) + size > dxil.size() || size < 24)
            return fail(why, "XBCH entry runs past the DXIL part");
        const uint8_t* h = dxil.data() + off;
        // 'XBCH', u32 3, u32 stored, u32 0, u32 size, u32 0, then zlib
        if (memcmp(h, "XBCH", 4) != 0 || u32(h + 4) != 3 || u32(h + 12) || u32(h + 20) || u32(h + 8) != size - 24)
            return fail(why, "unexpected XBCH header");
        const uint32_t unpacked = u32(h + 16);
        std::vector<uint8_t>& blob = out.inflated.emplace_back(unpacked);
        uLongf got = unpacked;
        if (uncompress(blob.data(), &got, h + 24, size - 24) != Z_OK || got != unpacked)
            return fail(why, "XBCH payload does not inflate to its stated size");
        if (unpacked < 0x110 || memcmp(blob.data(), "FSSM", 4) != 0)
            return fail(why, "XBCH payload is not an FSSM blob");
    }
    out.patch_candidates = out.patches_applied = 0;
    uint64_t program = 0; // the container's runtime hash, only once a payload's code matches a record
    for (std::vector<uint8_t>& b : out.inflated) {
        Fssm f;
        f.blob = b;
        const uint64_t code_off = u64(b.data() + 0xc0), code_size = u64(b.data() + 0xc8);
        const uint64_t start = code_off + 0x28, end = code_off + code_size;
        if (end > b.size() || start > end || (end - start) % 4)
            return fail(why, "FSSM code runs past the payload");
        size_t words = (end - start) / 4;
        while (words && u32(b.data() + start + 4 * (words - 1)) == kCodeEnd)
            words--;
        const std::span<uint8_t> code = std::span<uint8_t>(b).subspan(start, words * 4);
        uint64_t code_fnv = 0;
        bool candidate = false;
        for (const CodePatch& p : code_patches()) {
            if (code.size() != p.len)
                continue;
            if (!code_fnv)
                code_fnv = fnv1a(code);
            if (!code_matches(code, p, code_fnv))
                continue;
            out.patch_candidates += !candidate;
            candidate = true;
            if (!program)
                program = program_hash(dxbc);
            if (p.program != program)
                continue; // the same code in a container no record names: left as it is (vkx_census lists these)
            memcpy(code.data() + p.at, p.to.data(), 4 * p.to.size());
            out.patches_applied++;
            break;
        }
        f.code = std::span<const uint8_t>(b).subspan(start, words * 4);
        f.code_end_words = uint32_t((end - start) / 4 - words);
        f.stage_byte = b[0x100];
        f.wave = (b[0xd4] & 0x20) ? 32 : 64;
        f.mode = u32(b.data() + 0x104);
        f.lds_bytes = u32(b.data() + 0x10c);
        out.fssm.push_back(f);
    }
    if (out.fssm.empty())
        return fail(why, "no FSSM payload");
    return true;
}

bool parse_fssm_resources(std::span<const uint8_t> blob, FssmResources& out) {
    out = {};
    const size_t n = blob.size();
    if (n < 0x138 || memcmp(blob.data(), "FSSM", 4) != 0)
        return false;
    const uint8_t* d = blob.data();
    constexpr uint64_t kDead = 0xDEADBEEFDEADBEEFull;
    auto ptr = [&](size_t o) -> size_t {
        if (o + 8 > n)
            return 0;
        const uint64_t v = u64(d + o);
        if (v == 0 || v == kDead || v > n - 0x10)
            return 0;
        return size_t(0x10 + v);
    };
    size_t base = 0xc0;
    for (size_t o = 0x18; o < 0x78; o += 8) {
        const size_t p = ptr(o);
        if (p && p + 0x78 <= n) {
            base = p;
            break;
        }
    }
    if (base + 0x78 > n)
        return false;

    const size_t ur_ptr = ptr(base + 0x30);
    const uint32_t ur_cnt = u32(d + base + 0x3c);
    if (ur_ptr && ur_cnt > 0 && uint64_t(ur_ptr) + uint64_t(ur_cnt) * 20ull <= n) {
        out.has_used_resources = true;
        for (uint32_t k = 0; k < ur_cnt; k++) {
            const uint8_t rtype = d[ur_ptr + size_t(k) * 20u];
            if (rtype == 3u) // XBSC_D3DSemanticType::UAV
                out.has_any_uav = true;
        }
    }

    size_t cur = ptr(base + 0x70);
    const size_t max_steps = std::min<size_t>(n / 24u + 1u, 4096u);
    for (size_t steps = 0; steps < max_steps && cur && cur + 24 <= n; steps++) {
        const size_t nxt = ptr(cur);
        const size_t dp = ptr(cur + 8);
        const uint32_t dsz = u32(d + cur + 16);
        const uint32_t ptype = u32(d + cur + 20);
        if (ptype == 7u && dp && uint64_t(dp) + uint64_t(dsz) <= n) {
            const size_t cnt = dsz / 16u;
            out.desc_loads.reserve(out.desc_loads.size() + cnt);
            for (size_t k = 0; k < cnt; k++) {
                const uint8_t* e = d + dp + k * 16u;
                const uint32_t ioff = u32(e);
                FssmDescLoad dl;
                dl.pc = ioff >= 0x18u ? (ioff - 0x18u) : ioff;
                dl.dynamic = e[4] == 2u;
                dl.res_class = e[5];
                dl.res_kind = e[6];
                dl.is_rov = (e[7] & 1u) != 0u;
                out.desc_loads.push_back(dl);
            }
        }
        if (nxt == cur)
            break;
        cur = nxt;
    }
    std::sort(out.desc_loads.begin(), out.desc_loads.end(),
              [](const FssmDescLoad& a, const FssmDescLoad& b) { return a.pc < b.pc; });
    return out.has_used_resources || !out.desc_loads.empty();
}

} // namespace xlat
