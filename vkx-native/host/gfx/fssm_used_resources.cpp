#include "gfx/fssm_used_resources.h"

#include <algorithm>
#include <cstring>
#include <zlib.h>

namespace host::gfx {

namespace {

bool parse_fssm_blob_used_resources(const uint8_t* d, size_t n, std::vector<FssmUsedResource>& out) {
    if (!d || n < 0x138u || std::memcmp(d, "FSSM", 4) != 0)
        return false;
    auto u32 = [&](size_t o) -> uint32_t {
        uint32_t v = 0;
        std::memcpy(&v, d + o, 4);
        return v;
    };
    auto u64 = [&](size_t o) -> uint64_t {
        uint64_t v = 0;
        std::memcpy(&v, d + o, 8);
        return v;
    };
    constexpr uint64_t kDead = 0xDEADBEEFDEADBEEFull;
    auto ptr = [&](size_t o) -> size_t {
        if (o + 8u > n)
            return 0;
        const uint64_t v = u64(o);
        if (v == 0 || v == kDead || v > n - 0x10u)
            return 0;
        return size_t(0x10u + v);
    };
    size_t base = 0xc0u;
    for (size_t o = 0x18u; o < 0x78u; o += 8u) {
        const size_t p = ptr(o);
        if (p && p + 0x78u <= n) {
            base = p;
            break;
        }
    }
    if (base + 0x78u > n)
        return false;

    const size_t ur_ptr = ptr(base + 0x30u);
    const uint32_t ur_cnt = u32(base + 0x3cu);
    if (ur_cnt == 0)
        return true; // valid FSSM payload referencing zero resources
    if (!ur_ptr || uint64_t(ur_ptr) + uint64_t(ur_cnt) * 20ull > n)
        return false;

    out.reserve(out.size() + ur_cnt);
    for (uint32_t k = 0; k < ur_cnt; ++k) {
        const uint8_t* e = d + ur_ptr + size_t(k) * 20u;
        FssmUsedResource r{};
        r.resource_type = e[0];
        r.root_type = e[1];
        std::memcpy(&r.table_offset_dwords, e + 4, 4);
        r.reg_count = e[16];
        r.orig_slot = e[18];
        const uint8_t bf = e[19];
        r.dynamically_indexed = ((bf >> 2u) & 1u) != 0u;
        r.local_rootsig = ((bf >> 3u) & 1u) != 0u;
        out.push_back(r);
    }
    return true;
}

uint8_t resource_type_priority(uint8_t rt) noexcept {
    // Prefer UAV (writable) over CBV over SRV if two entries reference the same descriptor slot.
    if (rt == 3u)
        return 3u;
    if (rt == 2u)
        return 2u;
    return 1u;
}

uint32_t read_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}

uint64_t read_u64_le(const uint8_t* p) noexcept {
    uint64_t v = 0;
    std::memcpy(&v, p, 8);
    return v;
}

bool inflate_fssm_blob(const void* data, size_t size, uint32_t payload_index, std::vector<uint8_t>& out) {
    out.clear();
    if (!data || size < 32u)
        return false;
    const auto* base = static_cast<const uint8_t*>(data);
    if (std::memcmp(base, "DXBC", 4) != 0)
        return false;
    const uint32_t chunk_count = read_u32_le(base + 28u);
    if (chunk_count == 0 || chunk_count > 64u || 32u + size_t(chunk_count) * 4u > size)
        return false;
    const uint8_t* dxil = nullptr;
    size_t dxil_size = 0;
    for (uint32_t i = 0; i < chunk_count; ++i) {
        const uint32_t off = read_u32_le(base + 32u + size_t(i) * 4u);
        if (size_t(off) + 8u > size)
            return false;
        const uint32_t tag = read_u32_le(base + off);
        const uint32_t csize = read_u32_le(base + off + 4u);
        if (size_t(off) + 8u + csize > size)
            return false;
        if (tag == 0x4C495844u /*DXIL*/) {
            dxil = base + off + 8u;
            dxil_size = csize;
            break;
        }
    }
    if (!dxil || dxil_size < 16u)
        return false;
    size_t at = 0;
    for (; at + 4u <= dxil_size; ++at) {
        if (std::memcmp(dxil + at, "XDAT", 4) == 0)
            break;
    }
    if (at + 12u > dxil_size)
        return false;
    const uint32_t entries = read_u32_le(dxil + at + 4u);
    if (entries == 0 || at + 12u + size_t(entries) * 12u > dxil_size)
        return false;
    struct XbchSlice {
        const uint8_t* hdr = nullptr;
        uint32_t size = 0;
    };
    std::vector<XbchSlice> slices;
    for (uint32_t k = 0; k < entries; ++k) {
        const uint8_t* e = dxil + at + 12u + size_t(k) * 12u;
        const uint32_t tag = read_u32_le(e);
        const uint32_t off = read_u32_le(e + 4u);
        const uint32_t sz = read_u32_le(e + 8u);
        if (tag != 0x0du)
            continue;
        if (size_t(off) + sz > dxil_size || sz < 24u)
            return false;
        slices.push_back({dxil + off, sz});
    }
    if (slices.empty())
        return false;
    const XbchSlice& sel = slices[payload_index < slices.size() ? payload_index : 0u];
    const uint8_t* h = sel.hdr;
    if (std::memcmp(h, "XBCH", 4) != 0 || read_u32_le(h + 4u) != 3u || read_u32_le(h + 12u) != 0u ||
        read_u32_le(h + 20u) != 0u || read_u32_le(h + 8u) != sel.size - 24u)
        return false;
    const uint32_t unpacked = read_u32_le(h + 16u);
    if (unpacked < 0x138u || unpacked > (64u << 20))
        return false;
    out.resize(unpacked);
    uLongf got = unpacked;
    if (uncompress(out.data(), &got, h + 24u, sel.size - 24u) != Z_OK || got != unpacked) {
        out.clear();
        return false;
    }
    if (std::memcmp(out.data(), "FSSM", 4) != 0) {
        out.clear();
        return false;
    }
    return true;
}

} // namespace

bool decode_fssm_used_resources(const void* data, size_t size, uint32_t payload_index,
                                std::vector<FssmUsedResource>& out) {
    std::vector<uint8_t> inflated;
    if (!inflate_fssm_blob(data, size, payload_index, inflated))
        return false;
    return parse_fssm_blob_used_resources(inflated.data(), inflated.size(), out);
}

bool decode_fssm_direct_heap_access(const void* data, size_t size, uint32_t payload_index, FssmDirectHeapAccess& out) {
    out = FssmDirectHeapAccess{false, true, true, true, true};
    std::vector<uint8_t> inflated;
    if (!inflate_fssm_blob(data, size, payload_index, inflated))
        return false;
    const uint8_t* d = inflated.data();
    const size_t n = inflated.size();
    if (n < 0x138u || std::memcmp(d, "FSSM", 4) != 0)
        return false;
    constexpr uint64_t kDead = 0xDEADBEEFDEADBEEFull;
    auto ptr = [&](size_t o) -> size_t {
        if (o + 8u > n)
            return 0;
        const uint64_t v = read_u64_le(d + o);
        if (v == 0 || v == kDead || v > n - 0x10u)
            return 0;
        return size_t(0x10u + v);
    };
    size_t base = 0xc0u;
    for (size_t o = 0x18u; o < 0x78u; o += 8u) {
        const size_t p = ptr(o);
        if (p && p + 0x78u <= n) {
            base = p;
            break;
        }
    }
    if (base + 0x78u > n)
        return false;
    auto ptr_checked = [&](size_t o, size_t& out_off) -> bool {
        out_off = 0;
        if (o + 8u > n)
            return false;
        const uint64_t v = read_u64_le(d + o);
        if (v == 0 || v == kDead)
            return true;
        if (v > n - 0x10u)
            return false;
        out_off = size_t(0x10u + v);
        return true;
    };
    size_t cur = 0;
    if (!ptr_checked(base + 0x70u, cur))
        return false;
    FssmDirectHeapAccess acc{true, false, false, false, false};
    uint32_t steps = 0;
    while (cur != 0) {
        if (cur + 24u > n || steps >= 64u)
            return false;
        ++steps;
        size_t nxt = 0;
        size_t dp = 0;
        if (!ptr_checked(cur, nxt) || !ptr_checked(cur + 8u, dp) || nxt == cur)
            return false;
        const uint32_t dsz = read_u32_le(d + cur + 16u);
        const uint32_t ptype = read_u32_le(d + cur + 20u);
        if (ptype == 7u) {
            if (dsz > 0 && (!dp || uint64_t(dp) + uint64_t(dsz) > n || (dsz % 16u) != 0u))
                return false;
            const uint32_t cnt = dsz / 16u;
            for (uint32_t k = 0; k < cnt; ++k) {
                const uint8_t* e = d + dp + size_t(k) * 16u;
                const uint8_t kind = e[4];  // 2 = Dynamic (ResourceDescriptorHeap / SamplerDescriptorHeap)
                const uint8_t rcls = e[5];  // 0=SRV, 1=UAV, 2=CBV, 3=SAMPLER (hlsl::DXIL::ResourceClass)
                const uint8_t rkind = e[6]; // 1..9=Texture*, 10..13/15=Buffer/CBV/TBuffer, 14=Sampler, 16=RTAS
                if (kind != 2u)
                    continue;
                if (rcls == 3u && rkind == 14u)
                    continue; // SamplerDescriptorHeap: samplers never access mutable buffers or images
                if (rcls == 1u || rcls > 3u) {
                    acc.uav_any = true;
                    acc.read_buffer = true;
                    acc.read_image = true;
                    if (!(rkind >= 10u && rkind <= 16u))
                        acc.uav_image = true;
                } else if (rcls == 0u || rcls == 2u) {
                    if (rkind >= 1u && rkind <= 9u) {
                        acc.read_image = true;
                    } else if ((rkind >= 10u && rkind <= 13u) || rkind == 15u || rkind == 16u) {
                        acc.read_buffer = true;
                    } else {
                        acc.read_buffer = true;
                        acc.read_image = true;
                    }
                } else {
                    // rcls == 3 (SAMPLER) with unexpected non-sampler rkind: fail closed.
                    acc.uav_any = true;
                    acc.uav_image = true;
                    acc.read_buffer = true;
                    acc.read_image = true;
                }
            }
        }
        cur = nxt;
    }
    // A valid FSSM payload whose metadata list terminates cleanly with no ptype==7 node (e.g. a passthrough VS with
    // zero resource loads) performs zero descriptor loads, so all dynamic direct-heap flags stay false.
    out = acc;
    return true;
}

bool decode_fssm_direct_uav_image_access(const void* data, size_t size, uint32_t payload_index,
                                         bool& out_has_direct_uav_img) {
    FssmDirectHeapAccess acc{};
    if (!decode_fssm_direct_heap_access(data, size, payload_index, acc)) {
        out_has_direct_uav_img = true;
        return false;
    }
    out_has_direct_uav_img = acc.uav_image;
    return true;
}

uint8_t analyze_rdna2_ps_const_one_alpha_mrt_mask(const uint32_t* code, size_t words) noexcept {
    if (!code || words == 0)
        return 0;

    enum class VgprVal : uint8_t { Unknown = 0, OneF32 = 1, PackedHiOneF16 = 2 };
    VgprVal vgpr[256]{};

    constexpr uint32_t kInlineOneF32 = 242u;
    constexpr uint32_t kSdwa = 249u;
    constexpr uint32_t kDpp16 = 250u;
    constexpr uint32_t kDpp8 = 233u;
    constexpr uint32_t kDpp8Fi = 234u;
    constexpr uint32_t kLiteral = 255u;
    constexpr uint32_t kOneF32Bits = 0x3f800000u;

    auto is_ext_src = [](uint32_t s) noexcept { return s == kSdwa || s == kDpp16 || s == kDpp8 || s == kDpp8Fi; };
    auto clear_vgpr_range = [&](uint32_t base, uint32_t count) noexcept {
        for (uint32_t k = 0; k < count; ++k)
            vgpr[(base + k) & 0xffu] = VgprVal::Unknown;
    };

    auto is_vop1_64bit_dst = [](uint32_t op) noexcept {
        switch (op) {
        case 4u:
        case 16u:
        case 22u:
        case 23u:
        case 24u:
        case 25u:
        case 26u:
        case 47u:
        case 49u:
        case 52u:
        case 61u:
        case 62u:
            return true;
        default:
            return false;
        }
    };
    auto is_vop3_64bit_dst = [](uint32_t op) noexcept {
        switch (op) {
        case 332u:
        case 352u:
        case 356u:
        case 357u:
        case 358u:
        case 359u:
        case 360u:
        case 366u:
        case 368u:
        case 370u:
        case 371u:
        case 372u:
        case 374u:
        case 375u:
        case 388u:
        case 400u:
        case 406u:
        case 407u:
        case 408u:
        case 409u:
        case 410u:
        case 431u:
        case 433u:
        case 436u:
        case 445u:
        case 446u:
        case 767u:
        case 768u:
        case 769u:
            return true;
        default:
            return false;
        }
    };

    uint8_t mrt_const_one_alpha = 0;
    uint8_t mrt_seen = 0;
    bool ended = false;

    size_t i = 0;
    while (i < words) {
        const uint32_t w = code[i];
        if (!(w >> 31)) { // VOP1, VOPC, VOP2
            const uint32_t o = (w >> 25) & 0x3fu;
            const uint32_t s0 = w & 0x1ffu;
            const bool ext = is_ext_src(s0);
            const bool lit = (s0 == kLiteral);
            if (o == 0x3fu) { // VOP1
                const uint32_t op = (w >> 9) & 0xffu;
                const uint32_t vdst = (w >> 17) & 0xffu;
                const size_t len = (lit || ext) ? 2u : 1u;
                if (i + len > words)
                    return 0;
                // Reject indirect VGPR writes/swaps (v_movrel*, v_swap*).
                if ((op >= 0x42u && op <= 0x48u) || op == 0x65u || op == 0x68u)
                    return 0;
                if (op == 1u /*v_mov_b32*/ && !ext) {
                    if (s0 == kInlineOneF32 || (lit && code[i + 1] == kOneF32Bits))
                        vgpr[vdst] = VgprVal::OneF32;
                    else if (s0 >= 256u && s0 < 512u)
                        vgpr[vdst] = vgpr[s0 - 256u];
                    else
                        vgpr[vdst] = VgprVal::Unknown;
                } else {
                    clear_vgpr_range(vdst, is_vop1_64bit_dst(op) ? 2u : 1u);
                }
                i += len;
            } else if (o == 0x3eu) { // VOPC
                const uint32_t op = (w >> 17) & 0xffu;
                const size_t len = (lit || ext) ? 2u : 1u;
                if (i + len > words)
                    return 0;
                // Any v_cmpx_* writes EXEC (pixel discard / lane kill).
                if ((op & 0x10u) != 0u)
                    return 0;
                i += len;
            } else { // VOP2 (all GFX10 VOP2 ops write a single 32-bit vdst)
                const uint32_t vdst = (w >> 17) & 0xffu;
                const uint32_t s1 = (w >> 9) & 0xffu;
                const bool is_k = (o == 32u || o == 33u || o == 44u || o == 45u || o == 55u || o == 56u);
                const size_t len = (is_k || lit || ext) ? 2u : 1u;
                if (i + len > words)
                    return 0;
                if (o == 47u /*v_cvt_pkrtz_f16_f32*/ && !ext) {
                    vgpr[vdst] = (vgpr[s1] == VgprVal::OneF32) ? VgprVal::PackedHiOneF16 : VgprVal::Unknown;
                } else {
                    vgpr[vdst] = VgprVal::Unknown;
                }
                i += len;
            }
        } else if (!((w >> 30) & 1u)) { // Scalar (SOP1, SOPC, SOPP, SOPK, SOP2)
            const uint32_t o7 = (w >> 23) & 0x7fu;
            if (o7 == 0x7du) { // SOP1
                const uint32_t op = (w >> 8) & 0xffu;
                const uint32_t sdst = (w >> 16) & 0x7fu;
                const uint32_t s0 = w & 0xffu;
                const size_t len = (s0 == kLiteral) ? 2u : 1u;
                if (i + len > words)
                    return 0;
                // Reject PC-changing, saveexec/wrexec, and EXEC-writing scalar ops.
                if (sdst == 126u || sdst == 127u || op == 32u || op == 33u || op == 34u || (op >= 36u && op <= 43u) ||
                    (op >= 55u && op <= 58u) || (op >= 60u && op <= 71u))
                    return 0;
                i += len;
            } else if (o7 == 0x7eu) { // SOPC
                const uint32_t s0 = w & 0xffu;
                const uint32_t s1 = (w >> 8) & 0xffu;
                const size_t len = (s0 == kLiteral || s1 == kLiteral) ? 2u : 1u;
                if (i + len > words)
                    return 0;
                i += len;
            } else if (o7 == 0x7fu) { // SOPP
                const uint32_t op = (w >> 16) & 0x7fu;
                if (op == 1u /*s_endpgm*/ || op == 27u /*s_endpgm_saved*/ || op == 30u /*s_endpgm_ordered_ps_done*/ ||
                    op == 31u /*s_code_end*/) {
                    ended = true;
                    break;
                }
                // Only allow pure wait/hint/mode SOPPs; bail on any branch, kill, barrier, trap, etc.
                if (op != 0u /*s_nop*/ && op != 12u /*s_waitcnt*/ && op != 32u /*s_inst_prefetch*/ &&
                    op != 33u /*s_clause*/ && op != 34u /*s_wait_idle*/ && op != 35u /*s_waitcnt_depctr*/ &&
                    op != 36u /*s_round_mode*/ && op != 37u /*s_denorm_mode*/)
                    return 0;
                i += 1u;
            } else if (o7 >= 0x60u) { // SOPK
                const uint32_t op = (w >> 23) & 0x1fu;
                const uint32_t sdst = (w >> 16) & 0x7fu;
                const size_t len = (op == 21u /*s_setreg_imm32_b32*/) ? 2u : 1u;
                if (i + len > words)
                    return 0;
                if (sdst == 126u || sdst == 127u)
                    return 0;
                i += len;
            } else { // SOP2
                const uint32_t sdst = (w >> 16) & 0x7fu;
                const uint32_t s0 = w & 0xffu;
                const uint32_t s1 = (w >> 8) & 0xffu;
                const size_t len = (s0 == kLiteral || s1 == kLiteral) ? 2u : 1u;
                if (i + len > words)
                    return 0;
                if (sdst == 126u || sdst == 127u)
                    return 0;
                i += len;
            }
        } else if ((w >> 26) == 0x32u) { // VINTRP
            const uint32_t vdst = (w >> 18) & 0xffu;
            vgpr[vdst] = VgprVal::Unknown;
            i += 1u;
        } else {
            if (i + 2u > words)
                return 0;
            const uint32_t w1 = code[i + 1];
            switch (w >> 26) {
            case 0x35u: { // VOP3
                const uint32_t op = (w >> 16) & 0x3ffu;
                const uint32_t vdst = w & 0xffu;
                const uint32_t s0 = w1 & 0x1ffu;
                const uint32_t s1 = (w1 >> 9) & 0x1ffu;
                const uint32_t s2 = (w1 >> 18) & 0x1ffu;
                const bool has_lit = (s0 == kLiteral || s1 == kLiteral || s2 == kLiteral);
                const size_t len = has_lit ? 3u : 2u;
                if (i + len > words)
                    return 0;
                // Bail on v_cmpx_* (writes EXEC) and v_movrel* (indirect VGPR writes).
                if ((op < 256u && (op & 0x10u) != 0u) || (op >= 0x1c2u && op <= 0x1c8u))
                    return 0;
                const bool no_mods = (((w >> 8) & 7u) == 0u) && ((w1 >> 27) == 0u);
                if (op == 385u /*v_mov_b32*/ && no_mods) {
                    if (s0 == kInlineOneF32 || (s0 == kLiteral && code[i + 2] == kOneF32Bits))
                        vgpr[vdst] = VgprVal::OneF32;
                    else if (s0 >= 256u && s0 < 512u)
                        vgpr[vdst] = vgpr[s0 - 256u];
                    else
                        vgpr[vdst] = VgprVal::Unknown;
                } else if (op == 303u /*v_cvt_pkrtz_f16_f32*/ && no_mods) {
                    const bool s1_is_one = (s1 == kInlineOneF32) || (s1 == kLiteral && code[i + 2] == kOneF32Bits) ||
                                           (s1 >= 256u && s1 < 512u && vgpr[s1 - 256u] == VgprVal::OneF32);
                    vgpr[vdst] = s1_is_one ? VgprVal::PackedHiOneF16 : VgprVal::Unknown;
                } else if (op >= 256u) {
                    clear_vgpr_range(vdst, is_vop3_64bit_dst(op) ? 2u : 1u);
                }
                i += len;
                break;
            }
            case 0x33u: { // VOP3P (all GFX10 VOP3P ops write a single 32-bit vdst)
                const uint32_t vdst = w & 0xffu;
                const uint32_t s0 = w1 & 0x1ffu;
                const uint32_t s1 = (w1 >> 9) & 0x1ffu;
                const uint32_t s2 = (w1 >> 18) & 0x1ffu;
                const size_t len = (s0 == kLiteral || s1 == kLiteral || s2 == kLiteral) ? 3u : 2u;
                if (i + len > words)
                    return 0;
                vgpr[vdst] = VgprVal::Unknown;
                i += len;
                break;
            }
            case 0x36u:   // DS
            case 0x37u: { // FLAT / GLOBAL / SCRATCH
                const uint32_t vdst = (w1 >> 24) & 0xffu;
                clear_vgpr_range(vdst, 8u);
                i += 2u;
                break;
            }
            case 0x38u:
            case 0x39u:
            case 0x3au: { // MUBUF / MTBUF
                const uint32_t vdst = (w1 >> 8) & 0xffu;
                clear_vgpr_range(vdst, 8u);
                i += 2u;
                break;
            }
            case 0x3cu: { // MIMG
                const size_t len = 2u + ((w >> 1) & 3u);
                if (i + len > words)
                    return 0;
                const uint32_t vdst = (w1 >> 8) & 0xffu;
                clear_vgpr_range(vdst, 8u);
                i += len;
                break;
            }
            case 0x3du: // SMEM (writes SGPRs only)
                i += 2u;
                break;
            case 0x3eu: { // EXP
                const uint32_t en = w & 0xfu;
                const uint32_t target = (w >> 4) & 0x3fu;
                const bool compr = ((w >> 10) & 1u) != 0u;
                const uint32_t vsrc1 = (w1 >> 8) & 0xffu;
                const uint32_t vsrc3 = (w1 >> 24) & 0xffu;
                if (target == 9u /*null / kill export*/)
                    return 0;
                if (target < 8u) {
                    const uint8_t bit = static_cast<uint8_t>(1u << target);
                    if ((mrt_seen & bit) != 0u) {
                        // Multiple exports to the same MRT: stay conservative.
                        mrt_const_one_alpha &= static_cast<uint8_t>(~bit);
                    } else {
                        mrt_seen |= bit;
                        // In RDNA2 compressed export (compr=1), vsrc0 holds packed (R,G) and vsrc1 holds packed (B,A).
                        const bool alpha_one = compr ? ((en & 0xfu) == 0xfu && vgpr[vsrc1] == VgprVal::PackedHiOneF16)
                                                     : ((en & 0xfu) == 0xfu && vgpr[vsrc3] == VgprVal::OneF32);
                        if (alpha_one)
                            mrt_const_one_alpha |= bit;
                    }
                }
                i += 2u;
                break;
            }
            default:
                return 0;
            }
        }
    }

    return ended ? mrt_const_one_alpha : 0u;
}

uint8_t decode_ps_const_one_alpha_mrt_mask(const void* data, size_t size, uint32_t payload_index) {
    std::vector<uint8_t> inflated;
    if (!inflate_fssm_blob(data, size, payload_index, inflated))
        return 0;
    const uint64_t code_off = read_u64_le(inflated.data() + 0xc0u);
    const uint64_t code_size = read_u64_le(inflated.data() + 0xc8u);
    const uint64_t start = code_off + 0x28u;
    const uint64_t end = code_off + code_size;
    if (code_size < 0x28u || end > inflated.size() || start > end || ((end - start) & 3u) != 0u)
        return 0;
    size_t words = static_cast<size_t>((end - start) / 4u);
    std::vector<uint32_t> code(words);
    std::memcpy(code.data(), inflated.data() + start, words * 4u);
    constexpr uint32_t kCodeEnd = 0xbf9f0000u;
    while (words > 0 && code[words - 1] == kCodeEnd)
        --words;
    return analyze_rdna2_ps_const_one_alpha_mrt_mask(code.data(), words);
}

bool analyze_rdna2_uses_images(const uint32_t* code, size_t words, bool& out_uses_images) noexcept {
    out_uses_images = true;
    if (!code || words == 0)
        return false;
    constexpr uint32_t kSdwa = 249u;
    constexpr uint32_t kDpp16 = 250u;
    constexpr uint32_t kDpp8 = 233u;
    constexpr uint32_t kDpp8Fi = 234u;
    constexpr uint32_t kLiteral = 255u;
    auto is_ext_src = [](uint32_t s) noexcept { return s == kSdwa || s == kDpp16 || s == kDpp8 || s == kDpp8Fi; };

    size_t i = 0;
    while (i < words) {
        const uint32_t w = code[i];
        if (!(w >> 31)) { // VOP1, VOPC, VOP2
            const uint32_t o = (w >> 25) & 0x3fu;
            const uint32_t s0 = w & 0x1ffu;
            const bool ext = is_ext_src(s0);
            const bool lit = (s0 == kLiteral);
            if (o == 0x3fu || o == 0x3eu) { // VOP1 / VOPC
                const size_t len = (lit || ext) ? 2u : 1u;
                if (i + len > words)
                    return false;
                i += len;
            } else { // VOP2
                const bool is_k = (o == 32u || o == 33u || o == 44u || o == 45u || o == 55u || o == 56u);
                const size_t len = (is_k || lit || ext) ? 2u : 1u;
                if (i + len > words)
                    return false;
                i += len;
            }
        } else if (!((w >> 30) & 1u)) { // Scalar (SOP1, SOPC, SOPP, SOPK, SOP2)
            const uint32_t o7 = (w >> 23) & 0x7fu;
            if (o7 == 0x7du) { // SOP1
                const uint32_t s0 = w & 0xffu;
                const size_t len = (s0 == kLiteral) ? 2u : 1u;
                if (i + len > words)
                    return false;
                i += len;
            } else if (o7 == 0x7eu) { // SOPC
                const uint32_t s0 = w & 0xffu;
                const uint32_t s1 = (w >> 8) & 0xffu;
                const size_t len = (s0 == kLiteral || s1 == kLiteral) ? 2u : 1u;
                if (i + len > words)
                    return false;
                i += len;
            } else if (o7 == 0x7fu) { // SOPP
                i += 1u;
            } else if (o7 >= 0x60u) { // SOPK
                const uint32_t op = (w >> 23) & 0x1fu;
                const size_t len = (op == 21u /*s_setreg_imm32_b32*/) ? 2u : 1u;
                if (i + len > words)
                    return false;
                i += len;
            } else { // SOP2
                const uint32_t s0 = w & 0xffu;
                const uint32_t s1 = (w >> 8) & 0xffu;
                const size_t len = (s0 == kLiteral || s1 == kLiteral) ? 2u : 1u;
                if (i + len > words)
                    return false;
                i += len;
            }
        } else if ((w >> 26) == 0x32u) { // VINTRP
            i += 1u;
        } else {
            if (i + 2u > words)
                return false;
            const uint32_t w1 = code[i + 1];
            switch (w >> 26) {
            case 0x35u:   // VOP3
            case 0x33u: { // VOP3P
                const uint32_t s0 = w1 & 0x1ffu;
                const uint32_t s1 = (w1 >> 9) & 0x1ffu;
                const uint32_t s2 = (w1 >> 18) & 0x1ffu;
                const size_t len = (s0 == kLiteral || s1 == kLiteral || s2 == kLiteral) ? 3u : 2u;
                if (i + len > words)
                    return false;
                i += len;
                break;
            }
            case 0x36u: // DS
            case 0x37u: // FLAT / GLOBAL / SCRATCH
            case 0x38u: // MUBUF
            case 0x39u: // MUBUF (16-bit)
            case 0x3au: // MTBUF
            case 0x3du: // SMEM
            case 0x3eu: // EXP
                i += 2u;
                break;
            case 0x3cu: // MIMG: any image instruction (sample, load, store, atomic, gather, query, bvh)
                out_uses_images = true;
                return true;
            default:
                return false;
            }
        }
    }
    out_uses_images = false;
    return true;
}

bool decode_cs_uses_images(const void* data, size_t size, uint32_t payload_index, bool& out_uses_images) {
    out_uses_images = true;
    std::vector<uint8_t> inflated;
    if (!inflate_fssm_blob(data, size, payload_index, inflated))
        return false;
    const uint64_t code_off = read_u64_le(inflated.data() + 0xc0u);
    const uint64_t code_size = read_u64_le(inflated.data() + 0xc8u);
    const uint64_t start = code_off + 0x28u;
    const uint64_t end = code_off + code_size;
    if (code_size < 0x28u || end > inflated.size() || start > end || ((end - start) & 3u) != 0u)
        return false;
    size_t words = static_cast<size_t>((end - start) / 4u);
    std::vector<uint32_t> code(words);
    std::memcpy(code.data(), inflated.data() + start, words * 4u);
    constexpr uint32_t kCodeEnd = 0xbf9f0000u;
    while (words > 0 && code[words - 1] == kCodeEnd)
        --words;
    return analyze_rdna2_uses_images(code.data(), words, out_uses_images);
}

bool decode_shader_used_table_slots(const void* data, size_t size, uint32_t payload_index, ShaderUsedTableSlots& out) {
    out = {};
    std::vector<FssmUsedResource> raw;
    if (!decode_fssm_used_resources(data, size, payload_index, raw))
        return false;
    out.known = true;
    for (const FssmUsedResource& r : raw) {
        if (r.local_rootsig || r.root_type != 3u /*DESCRIPTOR_TABLE_RANGE*/)
            continue;
        if (r.resource_type != 0u && r.resource_type != 2u && r.resource_type != 3u)
            continue; // skip samplers (1) and unknown semantic types
        if (r.orig_slot >= 64u)
            continue; // table_dynamic() conservatively returns true for param >= 64
        if (r.dynamically_indexed || (r.table_offset_dwords & 7u) != 0u) {
            out.dynamic_table_mask |= (1ull << r.orig_slot);
            continue;
        }
        out.slots.push_back({r.orig_slot, r.resource_type, r.table_offset_dwords / 8u});
    }
    std::sort(out.slots.begin(), out.slots.end(), [](const auto& a, const auto& b) {
        if (a.param != b.param)
            return a.param < b.param;
        if (a.slot != b.slot)
            return a.slot < b.slot;
        return resource_type_priority(a.resource_type) > resource_type_priority(b.resource_type);
    });
    auto dst = out.slots.begin();
    for (auto it = out.slots.begin(); it != out.slots.end(); ++it) {
        if (dst != out.slots.begin() && std::prev(dst)->param == it->param && std::prev(dst)->slot == it->slot)
            continue;
        *dst++ = *it;
    }
    out.slots.erase(dst, out.slots.end());
    return true;
}

} // namespace host::gfx
