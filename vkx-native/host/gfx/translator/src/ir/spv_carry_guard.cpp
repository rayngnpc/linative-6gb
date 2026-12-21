// The shift-add carry guard: see spv_carry_guard.h. Self-contained (SPIR-V words in, words out) so that a device test
// can run it on any module.
#include "spv_carry_guard.h"

#include <unordered_map>

namespace xlat::ir {

namespace {

enum : uint16_t {
    OpTypeBool = 20,
    OpTypeInt = 21,
    OpTypeVector = 23,
    OpConstant = 43,
    OpFunction = 54,
    OpSelect = 169,
    OpCompositeConstruct = 80,
    OpCompositeExtract = 81,
    OpCopyObject = 83,
    OpUConvert = 113,
    OpSConvert = 114,
    OpBitcast = 124,
    OpIAdd = 128,
    OpIMul = 132,
    OpIAddCarry = 149,
    OpIEqual = 170,
    OpINotEqual = 171,
    OpUGreaterThan = 172,
    OpUGreaterThanEqual = 174,
    OpULessThan = 176,
    OpULessThanEqual = 178,
    OpShiftRightLogical = 194,
    OpBitFieldUExtract = 203,
    OpShiftLeftLogical = 196,
    OpBitwiseOr = 197,
    OpBitwiseAnd = 199,
    OpNot = 200,
};

struct Guard {
    std::vector<uint32_t>& w;
    std::unordered_map<uint32_t, size_t> def;         // result id -> word offset of its instruction
    std::unordered_map<uint32_t, uint32_t> int_width; // OpTypeInt id -> width
    std::unordered_map<uint32_t, uint32_t> consts;    // 32-bit integer OpConstant id -> value
    size_t first_function = 0;

    uint16_t op_at(size_t at) const { return uint16_t(w[at] & 0xffff); }
    uint32_t wc_at(size_t at) const { return w[at] >> 16; }
    // The instruction defining `id`, or SIZE_MAX.
    size_t def_of(uint32_t id) const {
        const auto it = def.find(id);
        return it == def.end() ? SIZE_MAX : it->second;
    }
    uint32_t width_of_type(uint32_t ty) const {
        const auto it = int_width.find(ty);
        return it == int_width.end() ? 0 : it->second;
    }
    bool const_of(uint32_t id, uint32_t& v) const {
        const auto it = consts.find(id);
        if (it == consts.end())
            return false;
        v = it->second;
        return true;
    }
    // The top k bits of a 32-bit value are known to be clear: shifted left by k it drops nothing, so the fused
    // instruction's carry is the add's own.
    bool top_clear(uint32_t id, uint32_t k, int depth = 0) const {
        uint32_t v = 0;
        if (const_of(id, v))
            return (uint64_t(v) >> (32 - k)) == 0;
        const size_t at = def_of(id);
        if (at == SIZE_MAX || depth > 8)
            return false;
        const uint16_t op = op_at(at);
        const uint32_t wc = wc_at(at);
        if ((op == OpBitcast || op == OpCopyObject) && wc == 4)
            return width_of_type(w[at + 1]) == 32 && top_clear(w[at + 3], k, depth + 1);
        if (op == OpUConvert && wc == 4) {
            const size_t src = def_of(w[at + 3]);
            const uint32_t from = src == SIZE_MAX ? 0 : width_of_type(w[src + 1]);
            return from && from <= 32 - k;
        }
        if (op == OpShiftRightLogical && wc == 5)
            return amount(w[at + 4], v) && v >= k && v < 32;
        if (op == OpBitwiseAnd && wc == 5)
            return top_clear(w[at + 3], k, depth + 1) || top_clear(w[at + 4], k, depth + 1);
        if (op == OpSelect && wc == 6)
            return top_clear(w[at + 4], k, depth + 1) && top_clear(w[at + 5], k, depth + 1);
        if (op == OpBitFieldUExtract && wc == 6)
            return const_of(w[at + 5], v) && v <= 32 - k; // a field of at most 32 - k bits
        return false;
    }
    // A 32-bit value NIR sees as ishl by 1..4 of a value whose top bits may be set.
    bool shiftish(uint32_t id, int depth = 0) const {
        const size_t at = def_of(id);
        if (at == SIZE_MAX || depth > 8 || width_of_type(w[at + 1]) != 32)
            return false;
        const uint16_t op = op_at(at);
        const uint32_t wc = wc_at(at);
        if ((op == OpBitcast || op == OpCopyObject) && wc == 4)
            return shiftish(w[at + 3], depth + 1);
        if (wc != 5)
            return false;
        const uint32_t a = w[at + 3], b = w[at + 4];
        uint32_t k = 0;
        if (op == OpShiftLeftLogical)
            return amount(b, k) && k >= 1 && k <= 4 && !top_clear(a, k);
        if (op == OpIMul) {
            const bool ca = const_of(a, k);
            if (!ca && !const_of(b, k))
                return false;
            const uint32_t n = k == 2 ? 1 : k == 4 ? 2 : k == 8 ? 3 : k == 16 ? 4 : 0;
            return n && !top_clear(ca ? b : a, n);
        }
        if (op == OpIAdd)
            return a == b && !top_clear(a, 1);
        return false;
    }
    // A constant shift amount, also as constant & constant (the emitter's modulo).
    bool amount(uint32_t id, uint32_t& k) const {
        if (const_of(id, k))
            return true;
        const size_t at = def_of(id);
        uint32_t x = 0, y = 0;
        if (at != SIZE_MAX && op_at(at) == OpBitwiseAnd && wc_at(at) == 5 && const_of(w[at + 3], x) &&
            const_of(w[at + 4], y)) {
            k = x & y;
            return true;
        }
        return false;
    }
    // A 64-bit value whose low word NIR sees as ishl by 1..4.
    bool low_shiftish(uint32_t id, int depth = 0) const {
        const size_t at = def_of(id);
        if (at == SIZE_MAX || depth > 8)
            return false;
        const uint16_t op = op_at(at);
        if (wc_at(at) != 4)
            return false;
        const uint32_t src = w[at + 3];
        if (op == OpUConvert || op == OpSConvert)
            return shiftish(src);
        if (op == OpCopyObject)
            return low_shiftish(src, depth + 1);
        if (op == OpBitcast) {
            const size_t v = def_of(src);
            if (v != SIZE_MAX && op_at(v) == OpCompositeConstruct && wc_at(v) == 5)
                return shiftish(w[v + 3]);
            return low_shiftish(src, depth + 1);
        }
        return false;
    }
};

void put(std::vector<uint32_t>& out, uint16_t op, std::initializer_list<uint32_t> a) {
    out.push_back(uint32_t(a.size() + 1) << 16 | op);
    out.insert(out.end(), a);
}

} // namespace

uint32_t guard_shift_add_carry(std::vector<uint32_t>& words, CarryGuardCounts* counts) {
    if (words.size() < 5)
        return 0;
    Guard g{words, {}, {}, {}, 0};
    std::vector<uint32_t>& w = words;
    uint32_t u32 = 0, uvec2 = 0;
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> vec_of;
    for (size_t i = 5; i < w.size();) {
        const uint32_t wc = w[i] >> 16;
        const uint16_t op = uint16_t(w[i] & 0xffff);
        if (!wc || i + wc > w.size())
            return 0; // not a module this pass understands: leave it alone
        if (op == OpTypeInt && wc == 4) {
            g.int_width[w[i + 1]] = w[i + 2];
            if (w[i + 2] == 32 && (!u32 || w[i + 3] == 0))
                u32 = w[i + 1];
        } else if (op == OpTypeVector && wc == 4) {
            vec_of[w[i + 1]] = {w[i + 2], w[i + 3]};
        } else if (op == OpConstant && wc == 4) {
            g.consts[w[i + 2]] = w[i + 3];
        } else if (op == OpFunction && !g.first_function) {
            g.first_function = i;
        }
        switch (op) {
        case OpConstant:
        case OpCompositeConstruct:
        case OpCompositeExtract:
        case OpCopyObject:
        case OpUConvert:
        case OpSConvert:
        case OpBitcast:
        case OpIAdd:
        case OpIMul:
        case OpIAddCarry:
        case OpShiftLeftLogical:
        case OpShiftRightLogical:
        case OpBitwiseAnd:
        case OpSelect:
        case OpBitFieldUExtract:
            if (wc >= 3)
                g.def[w[i + 2]] = i;
            break;
        default:
            break;
        }
        i += wc;
    }
    // Constants of a 64-bit type have four words: only 32-bit ones count as shift amounts and factors.
    for (auto it = g.consts.begin(); it != g.consts.end();) {
        const size_t at = g.def_of(it->first);
        it = (at != SIZE_MAX && g.width_of_type(w[at + 1]) == 32) ? std::next(it) : g.consts.erase(it);
    }
    if (u32)
        for (const auto& [id, v] : vec_of)
            if (v.first == u32 && v.second == 2) {
                uvec2 = id;
                break;
            }

    // The sites, by word offset: 1 a carry compare (2 negated), 3 an IAddCarry carry, 4 a 64-bit add.
    std::vector<std::pair<size_t, int>> sites;
    for (size_t i = g.first_function; g.first_function && i < w.size(); i += w[i] >> 16) {
        const uint16_t op = uint16_t(w[i] & 0xffff);
        const uint32_t wc = w[i] >> 16;
        if (wc == 5 && (op == OpULessThan || op == OpUGreaterThanEqual || op == OpUGreaterThan ||
                        op == OpULessThanEqual)) {
            const bool sum_first = op == OpULessThan || op == OpUGreaterThanEqual;
            const uint32_t s = sum_first ? w[i + 3] : w[i + 4], x = sum_first ? w[i + 4] : w[i + 3];
            const size_t at = g.def_of(s);
            if (at != SIZE_MAX && g.op_at(at) == OpIAdd && g.wc_at(at) == 5 && g.width_of_type(w[at + 1]) == 32 &&
                (w[at + 3] == x || w[at + 4] == x) && (g.shiftish(w[at + 3]) || g.shiftish(w[at + 4])))
                sites.push_back({i, op == OpULessThan || op == OpUGreaterThan ? 1 : 2});
        } else if (op == OpCompositeExtract && wc == 5 && w[i + 4] == 1) {
            const size_t at = g.def_of(w[i + 3]);
            if (at != SIZE_MAX && g.op_at(at) == OpIAddCarry && g.wc_at(at) == 5 &&
                (g.shiftish(w[at + 3]) || g.shiftish(w[at + 4])))
                sites.push_back({i, 3});
        } else if (op == OpIAdd && wc == 5 && g.width_of_type(w[i + 1]) == 64 &&
                   (g.low_shiftish(w[i + 3]) || g.low_shiftish(w[i + 4]))) {
            sites.push_back({i, 4});
        }
    }
    if (sites.empty())
        return 0;

    // Globals the rewrites need, placed before the first function.
    uint32_t bound = w[3];
    std::vector<uint32_t> globals;
    if (!u32) {
        u32 = bound++;
        put(globals, OpTypeInt, {u32, 32, 0});
    }
    auto constant = [&](uint32_t v) {
        for (const auto& [id, value] : g.consts)
            if (value == v && g.def_of(id) != SIZE_MAX && w[g.def_of(id) + 1] == u32)
                return id;
        const uint32_t id = bound++;
        put(globals, OpConstant, {u32, id, v});
        g.consts[id] = v;
        return id;
    };
    const uint32_t c0 = constant(0), c31 = constant(31);
    bool need_vec = false;
    for (const auto& s : sites)
        need_vec |= s.second == 4;
    if (need_vec && !uvec2) {
        uvec2 = bound++;
        put(globals, OpTypeVector, {uvec2, u32, 2});
    }

    // (a & b) | ((a | b) & ~sum), of type t; returns its id.
    std::vector<uint32_t> out;
    out.reserve(w.size() + sites.size() * 40 + globals.size());
    auto majority = [&](uint32_t t, uint32_t a, uint32_t b, uint32_t sum) {
        const uint32_t both = bound++, either = bound++, not_sum = bound++, carried = bound++, m = bound++;
        put(out, OpBitwiseAnd, {t, both, a, b});
        put(out, OpBitwiseOr, {t, either, a, b});
        put(out, OpNot, {t, not_sum, sum});
        put(out, OpBitwiseAnd, {t, carried, either, not_sum});
        put(out, OpBitwiseOr, {t, m, both, carried});
        return m;
    };
    CarryGuardCounts n;
    out.insert(out.end(), w.begin(), w.begin() + ptrdiff_t(g.first_function));
    out.insert(out.end(), globals.begin(), globals.end());
    size_t from = g.first_function;
    for (const auto& [at, kind] : sites) {
        out.insert(out.end(), w.begin() + ptrdiff_t(from), w.begin() + ptrdiff_t(at));
        from = at + (w[at] >> 16);
        const uint32_t ty = w[at + 1], id = w[at + 2];
        if (kind == 1 || kind == 2) {
            const bool sum_first = (w[at] & 0xffff) == OpULessThan || (w[at] & 0xffff) == OpUGreaterThanEqual;
            const size_t add = g.def_of(sum_first ? w[at + 3] : w[at + 4]);
            const uint32_t t = w[add + 1];
            const uint32_t m = majority(t, w[add + 3], w[add + 4], w[add + 2]);
            const uint32_t top = bound++;
            put(out, OpShiftRightLogical, {t, top, m, c31});
            put(out, kind == 1 ? OpINotEqual : OpIEqual, {ty, id, top, c0});
            ++n.compares;
        } else if (kind == 3) {
            const size_t add = g.def_of(w[at + 3]);
            const uint32_t sum = bound++;
            put(out, OpCompositeExtract, {ty, sum, w[at + 3], 0});
            const uint32_t m = majority(ty, w[add + 3], w[add + 4], sum);
            put(out, OpShiftRightLogical, {ty, id, m, c31});
            ++n.add_carries;
        } else {
            uint32_t lo[2], hi[2];
            for (int k = 0; k < 2; ++k) {
                const uint32_t v = bound++;
                lo[k] = bound++;
                hi[k] = bound++;
                put(out, OpBitcast, {uvec2, v, w[at + 3 + k]});
                put(out, OpCompositeExtract, {u32, lo[k], v, 0});
                put(out, OpCompositeExtract, {u32, hi[k], v, 1});
            }
            const uint32_t sum = bound++;
            put(out, OpIAdd, {u32, sum, lo[0], lo[1]});
            const uint32_t m = majority(u32, lo[0], lo[1], sum);
            const uint32_t carry = bound++, his = bound++, high = bound++, pair = bound++;
            put(out, OpShiftRightLogical, {u32, carry, m, c31});
            put(out, OpIAdd, {u32, his, hi[0], hi[1]});
            put(out, OpIAdd, {u32, high, his, carry});
            put(out, OpCompositeConstruct, {uvec2, pair, sum, high});
            put(out, OpBitcast, {ty, id, pair});
            ++n.adds64;
        }
    }
    out.insert(out.end(), w.begin() + ptrdiff_t(from), w.end());
    out[3] = bound;
    words.swap(out);
    if (counts)
        *counts = n;
    return n.compares + n.add_carries + n.adds64;
}

} // namespace xlat::ir
