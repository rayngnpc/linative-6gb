#include "parts.h"

#include <algorithm>
#include <cstring>

namespace xlat {

const char* arg_kind_name(ArgKind k) {
    switch (k) {
    case ArgKind::table:
        return "table";
    case ArgKind::view_lo:
        return "view_lo";
    case ArgKind::view_hi:
        return "view_hi";
    case ArgKind::constant:
        return "constant";
    case ArgKind::res_heap:
        return "res_heap";
    case ArgKind::smp_heap:
        return "smp_heap";
    }
    return "?";
}

namespace {

// 0x1455ac920-0x1455ac976: MSB-first groups of `width` bits (3..18); leftover bits of a group are dropped.
size_t read_bits(const std::vector<uint8_t>& b, size_t pos, uint32_t width, uint32_t count,
                 std::vector<uint32_t>& out) {
    uint32_t acc = 0, have = 0;
    out.reserve(out.size() + count);
    for (uint32_t k = 0; k < count; k++) {
        while (have < width) {
            const uint8_t byte = pos < b.size() ? b[pos] : 0u;
            acc |= uint32_t(byte) << (24u - have);
            pos++;
            have += 8;
        }
        out.push_back(acc >> (32u - width));
        acc <<= width;
        have -= width;
    }
    return pos;
}

} // namespace

bool parse_root_signature(std::span<const uint8_t> priv, RootSig& out, std::string& why) {
    out = {};
    if (priv.size() < 8 || priv[0] != 0xdc || priv[1] != 0xe2) {
        why = "PRIV does not start dc e2";
        return false;
    }
    // The game's parser reads on into what follows a malformed part; we stop instead.
    std::vector<uint8_t> b(priv.begin() + 2, priv.end());
    const size_t real = b.size();
    b.resize(b.size() + 64, 0);
    out.nparams = b[0];
    out.flags = uint16_t(b[1] | b[2] << 8);
    out.id = uint16_t(b[3] | b[4] << 8);
    out.key = out.flags | uint32_t(out.id) << 16;
    size_t p = 6;
    for (uint32_t k = 0; k < out.nparams; k++) {
        if (p + 2 > real) {
            why = "PRIV ends inside a parameter";
            return false;
        }
        const uint32_t kind = b[p] & 3; // 0x1455ac6c8
        if (kind == 0) {                // table: 0x1455ac86d
            RootSig::Table t;
            t.space = (b[p] >> 2) & 3u;
            p += 2;
            t.dword = uint32_t(out.dwords.size());
            uint32_t* counts[4] = {&t.srv, &t.uav, &t.cbv, &t.sampler}; // the groups' fixed order (0x1455ac8c6..)
            for (int rtype = 0; rtype < 4; rtype++) {
                const uint8_t g = b[p];
                if (g == 0) {
                    p += 1;
                    continue;
                }
                const uint32_t count = uint32_t(b[p + 1]) << 4 | g >> 4;
                *counts[rtype] = count;
                p = read_bits(b, p + 2, (g & 0xf) + 3, count, t.regs);
            }
            out.tables.push_back(std::move(t));
            out.dwords.push_back(ArgKind::table);
        } else if (kind == 1) { // constants: 0x1455acbb3
            const uint32_t values = (b[p] >> 2) & 0x1f;
            for (uint32_t v = 0; v < values; v++)
                out.dwords.push_back(ArgKind::constant);
            p += 2;
        } else { // root SRV (2) or UAV (3): 0x1455acbdc, 0x1455acc55
            out.views.push_back({uint32_t(out.dwords.size()), kind == 3});
            out.dwords.push_back(ArgKind::view_lo);
            out.dwords.push_back(ArgKind::view_hi);
            p += 2;
        }
    }
    if (p > real) {
        why = "PRIV ends inside a parameter";
        return false;
    }
    if (out.flags & 0x400)
        out.dwords.push_back(ArgKind::res_heap);
    if (out.flags & 0x800)
        out.dwords.push_back(ArgKind::smp_heap);
    return true;
}

bool parse_psv0_resources(std::span<const uint8_t> psv, std::vector<PsvResource>& out) {
    out.clear();
    if (psv.size() < 4)
        return false;
    auto u32 = [&](size_t at) {
        uint32_t v = 0;
        memcpy(&v, psv.data() + at, 4);
        return v;
    };
    const uint32_t info_sz = u32(0);
    const size_t pos = 4u + size_t(info_sz);
    if (pos < 4u || pos + 4u > psv.size())
        return false;
    const uint32_t res_cnt = u32(pos);
    if (!res_cnt || pos + 8u > psv.size())
        return false;
    const uint32_t res_sz = u32(pos + 4u);
    if (res_sz < 16u)
        return false;
    const size_t base = pos + 8u;
    out.reserve(std::min<size_t>(res_cnt, (psv.size() - base) / res_sz));
    for (uint32_t i = 0; i < res_cnt; i++) {
        const size_t off = base + size_t(i) * size_t(res_sz);
        if (off + 16u > psv.size())
            break;
        const uint32_t rtype = u32(off);
        PsvResource r;
        switch (rtype) {
        case 1:
            r.slot_kind = SlotKind::sampler;
            break;
        case 2:
            r.slot_kind = SlotKind::cbv;
            break;
        case 3:
        case 4:
        case 5:
            r.slot_kind = SlotKind::srv;
            break;
        case 6:
        case 7:
        case 8:
        case 9:
            r.slot_kind = SlotKind::uav;
            break;
        default:
            r.slot_kind = SlotKind::unknown;
            break;
        }
        r.space = u32(off + 4u);
        r.lower = u32(off + 8u);
        r.upper = u32(off + 12u);
        if (res_sz >= 20u && off + 20u <= psv.size()) {
            const uint32_t k = u32(off + 16u);
            if (k <= uint32_t(PsvResourceKind::rt_acceleration_structure))
                r.kind = PsvResourceKind(k);
        }
        if (res_sz >= 24u && off + 24u <= psv.size())
            r.flags = u32(off + 20u);
        out.push_back(r);
    }
    return !out.empty();
}

bool parse_signature(std::span<const uint8_t> d, std::vector<SigElement>& out, std::string& why) {
    out.clear();
    auto u32 = [&](size_t at) {
        uint32_t v;
        memcpy(&v, d.data() + at, 4);
        return v;
    };
    if (d.size() < 8) {
        why = "signature part too short";
        return false;
    }
    const uint32_t n = u32(0), at = u32(4);
    if (at > d.size() || n > (d.size() - at) / 32) {
        why = "signature elements outside the part";
        return false;
    }
    for (uint32_t e = 0; e < n; e++) {
        const size_t o = at + 32 * size_t(e);
        SigElement el;
        el.stream = u32(o);
        const uint32_t name = u32(o + 4);
        el.index = u32(o + 8);
        el.system_value = u32(o + 12);
        el.component_type = u32(o + 16);
        el.reg = u32(o + 20);
        el.mask = d[o + 24];
        el.rw_mask = d[o + 25];
        el.min_precision = u32(o + 28);
        if (name >= d.size()) {
            why = "signature name outside the part";
            return false;
        }
        size_t end = name;
        while (end < d.size() && d[end])
            end++;
        el.semantic.assign(reinterpret_cast<const char*>(d.data()) + name, end - name);
        out.push_back(std::move(el));
    }
    return true;
}

bool param_slots(std::span<const uint8_t> fssm, bool pixel, const std::vector<SigElement>& sig,
                 std::vector<ParamSlot>& out, std::string& why) {
    out.clear();
    const size_t table = pixel ? 0x138 : 0x1dc, count_at = pixel ? 0x238 : 0x29c, stride = pixel ? 8 : 6;
    if (fssm.size() < count_at + 4)
        return why = "the FSSM payload is too short for its parameter table", false;
    uint32_t n = 0;
    std::memcpy(&n, fssm.data() + count_at, 4);
    if (n > 32 || table + n * stride > count_at)
        return why = "the FSSM parameter table lists " + std::to_string(n) + " slots", false;
    auto has_reg = [&](uint32_t r) {
        for (const SigElement& e : sig)
            if (e.reg == r)
                return true;
        return false;
    };
    std::vector<uint8_t> listed;
    for (uint32_t i = 0; i < n; i++) {
        const uint8_t* b = fssm.data() + table + i * stride;
        ParamSlot s;
        s.kind = b[0];
        s.reg_lo = b[1];
        // the slot's own index (vertex: byte 2, pixel: byte 3) is its position in every program of the corpus
        if ((pixel ? b[3] : b[2]) != i)
            return why = "the FSSM parameter table's slot " + std::to_string(i) + " names slot " +
                         std::to_string(pixel ? b[3] : b[2]),
                   false;
        if (!has_reg(s.reg_lo))
            return why = "the FSSM parameter table names register " + std::to_string(s.reg_lo) +
                         ", which the signature lacks",
                   false;
        s.packed = pixel ? (b[7] & 0x10) != 0 : b[5] == 3;
        out.push_back(s);
        listed.push_back(s.reg_lo);
    }
    // The second register of a packed slot: the 16-bit register after the slot's first that no slot lists, before the
    // next packed slot's first (a pixel program's: one it reads). A pixel program's byte 5 names it where it differs
    // from the first; where it repeats the first, the rule finds it (program 11945: TEXCOORD1 at register 3 and
    // TEXCOORD14 at register 6 share slot 1, byte 5 is 3, and the program reads attr1.z). A packed slot with none
    // carries one register.
    for (uint32_t i = 0; i < n; i++) {
        ParamSlot& s = out[i];
        if (!s.packed)
            continue;
        const uint8_t* b = fssm.data() + table + i * stride;
        if (pixel && b[5] != s.reg_lo) {
            if (!has_reg(b[5]))
                return why = "the FSSM parameter table pairs register " + std::to_string(b[5]) +
                             ", which the signature lacks",
                       false;
            s.reg_hi = b[5];
            continue;
        }
        uint32_t bound = 256;
        for (uint32_t j = i + 1; j < n; j++)
            if (out[j].packed) {
                bound = out[j].reg_lo;
                break;
            }
        int32_t hi = -1;
        for (const SigElement& e : sig)
            if (e.component_type == 6 && e.reg > s.reg_lo && e.reg < bound && (!pixel || e.rw_mask) &&
                std::find(listed.begin(), listed.end(), uint8_t(e.reg)) == listed.end() &&
                (hi < 0 || int32_t(e.reg) < hi))
                hi = int32_t(e.reg);
        s.reg_hi = int16_t(hi);
    }
    return true;
}

} // namespace xlat
