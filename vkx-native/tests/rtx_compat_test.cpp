#include "gfx/rtx_compat.h"
#include "gfx/translator/src/spirv.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace {
using namespace host::gfx::rtx_compat;
using namespace xlat::spv;
using Words = std::vector<uint32_t>;

void check(bool value, const char* text) {
    if (!value) {
        std::fprintf(stderr, "FAIL %s\n", text);
        std::exit(1);
    }
}
void emit(Words& words, Op op, std::initializer_list<uint32_t> args) {
    words.push_back((uint32_t(args.size() + 1) << 16) | op);
    words.insert(words.end(), args);
}
// Synthetic instruction fragments, not driver modules. The real modules are
// checked separately with spirv-val; no guest binaries are part of this test.
Words fixture(bool counted, bool wrong) {
    Words w{0x07230203, 0x10600, 0, 40, 0};
    emit(w, OpConstant, {1, 3, 0});
    emit(w, OpConstant, {1, 4, 1});
    emit(w, OpPhi, {2, 5, 6, 21, 7, 22});
    emit(w, OpPhi, {2, 8, counted ? 9u : 6u, 21, 10, 22});
    if (counted) {
        emit(w, OpINotEqual, {2, 11, 3, 12});
        emit(w, OpLogicalAnd, {2, 9, 13, 11});
        emit(w, OpPhi, {1, 14, 3, 21, 15, 22});
        emit(w, OpIAdd, {1, 15, 14, wrong ? 3u : 4u});
        emit(w, OpIEqual, {2, 16, 15, 12});
    } else {
        emit(w, OpLogicalNot, {2, 16, 17});
        emit(w, OpPhi, {2, 10, 18, 23, 19, 24});
        emit(w, OpLogicalAnd, {2, 19, 8, wrong ? 5u : 7u});
    }
    emit(w, OpLogicalAnd, {2, 25, 8, 16});
    emit(w, OpLogicalNot, {2, 26, 25});
    emit(w, OpLogicalAnd, {2, 7, 5, 26});
    emit(w, OpGroupNonUniformAny, {2, 27, 4, 7});
    return w;
}

// A second lane mask drops the same stopped lanes as the ballot-derived
// vote mask. An unrelated mask or counter must not match this recurrence.
Words water_fixture(bool wrong_mask = false, bool wrong_limit = false) {
    Words w{0x07230203, 0x10600, 0, 64, 0};
    emit(w, OpConstant, {1, 3, 0});
    emit(w, OpConstant, {1, 4, 1});
    emit(w, OpGroupNonUniformBallot, {50, 51, 52, 30});
    emit(w, OpBitwiseOr, {1, 31, 32, 33});
    emit(w, OpShiftRightLogical, {1, 34, 31, 35});
    emit(w, OpBitwiseAnd, {1, 36, 34, 4});
    emit(w, OpINotEqual, {2, 6, 36, 3});
    emit(w, OpSelect, {1, 37, 30, 38, wrong_limit ? 4u : 3u});
    emit(w, OpPhi, {2, 5, 6, 21, 7, 22});
    emit(w, OpPhi, {2, 8, 6, 21, 10, 22});
    emit(w, OpPhi, {1, 14, 3, 21, 15, 22});
    emit(w, OpPhi, {2, 39, 30, 21, 40, 22});
    emit(w, OpPhi, {2, 41, 30, 21, 42, 22});
    emit(w, OpIAdd, {1, 15, 14, 4});
    emit(w, OpINotEqual, {2, 11, 3, 12});
    emit(w, OpLogicalAnd, {2, 13, 39, 11});
    emit(w, OpUGreaterThan, {2, 17, 15, 37});
    emit(w, OpLogicalAnd, {2, 20, wrong_mask ? 8u : 39u, 17});
    emit(w, OpLogicalOr, {2, 16, 13, 20});
    emit(w, OpLogicalAnd, {2, 25, 8, 16});
    emit(w, OpLogicalAnd, {2, 43, 39, 16});
    emit(w, OpLogicalNot, {2, 26, 25});
    emit(w, OpLogicalAnd, {2, 7, 5, 26});
    emit(w, OpLogicalNot, {2, 44, 43});
    emit(w, OpLogicalAnd, {2, 42, 41, 44});
    emit(w, OpGroupNonUniformAny, {2, 27, 52, 7});
    emit(w, OpLogicalAnd, {2, 19, 8, 7});
    emit(w, OpLogicalAnd, {2, 45, 39, 42});
    emit(w, OpPhi, {2, 10, 18, 23, 19, 24});
    emit(w, OpPhi, {2, 40, 18, 23, 45, 24});
    return w;
}

void water_test() {
    static_assert(cache_kind(water_tiles, 17, false) == 17);
    static_assert(cache_kind(water_tiles, 17, true) == 0x575452564f544532ull);
    auto w = water_fixture();
    auto original = w;
    check(!simplify_vote(wind_boundary, w) && w == original, "water cannot match wind");
    check(simplify_vote(water_tiles, w), "water vote");
    auto at = std::find(w.begin() + 5, w.end(), (5u << 16) | OpULessThanEqual);
    check(at != w.end() && w.end() - at >= 20 && w[3] == 67 && w.size() == original.size() + 15,
          "water inserts three instructions");
    const Words expected{(5u << 16) | OpULessThanEqual, 2, 64, 15, 37,
                         (5u << 16) | OpIEqual, 2, 65, 3, 12,
                         (5u << 16) | OpLogicalAnd, 2, 66, 64, 65,
                         (5u << 16) | OpLogicalAnd, 2, 7, 5, 66};
    check(std::equal(expected.begin(), expected.end(), at), "inclusive bound and no hit");
    check(!simplify_vote(water_tiles, w), "water idempotence");
    auto truncated = original;
    truncated.pop_back();
    emit(original, OpGroupNonUniformAny, {2, 53, 52, 7});
    for (auto bad : {truncated, original, water_fixture(true), water_fixture(false, true)}) {
        auto copy = bad;
        check(!simplify_vote(water_tiles, bad) && bad == copy, "unmatched water loop unchanged");
    }
}
} // namespace

int main() {
    static_assert(anr_supported(0x1002, "AMD Radeon RX 9070 XT"));
    static_assert(anr_supported(0x10de, "GeForce RTX 3060"));
    static_assert(anr_supported(0x10de, "NVIDIA GeForce RTX 4090"));
    static_assert(anr_supported(0x10de, "NVIDIA GeForce RTX 5090"));
    static_assert(!anr_supported(0x10de, "GeForce RTX 2080 Ti"));
    static_assert(!anr_supported(0x10de, "GeForce GTX 1660"));
    static_assert(!anr_supported(0x10de, "NVIDIA RTX 5000"));
    static_assert(affected(0x10de, "NVIDIA GeForce RTX 3060"));
    static_assert(affected(0x10de, "GeForce RTX 3080 Ti Laptop GPU"));
    static_assert(affected(0x10de, "NVIDIA GeForce RTX 4070 Ti SUPER"));
    static_assert(affected(0x10de, "NVIDIA GeForce RTX 4090 D"));
    static_assert(!affected(0x10de, "NVIDIA GeForce RTX 5090"));
    static_assert(!affected(0x10de, "NVIDIA RTX 4000 Ada Generation"));
    static_assert(!affected(0x10de, "GeForce RTX 40900"));
    static_assert(!affected(0x1002, "GeForce RTX 3060"));
    static_assert(!affected(0x1002, "AMD Radeon RX 9070 XT"));
    constexpr uint64_t mib = 1u << 20, vram = 12288 * mib;
    static_assert(host_twin(true, 246 * mib, vram, true, true, true));
    static_assert(host_twin(true, 128 * mib, vram, true, true, true));
    static_assert(!host_twin(true, 127 * mib, vram, true, true, true));
    static_assert(!host_twin(true, 1024 * mib, vram, true, true, true));
    static_assert(!host_twin(true, vram, vram, true, true, true));
    static_assert(!host_twin(true, 256 * mib, 256 * mib, true, true, true));
    static_assert(!host_twin(false, 246 * mib, vram, true, true, true));
    static_assert(!host_twin(true, 246 * mib, vram, false, true, true));
    static_assert(!host_twin(true, 246 * mib, vram, true, false, true));
    static_assert(!host_twin(true, 246 * mib, vram, true, true, false));
    static_assert(cache_kind(42, 17, true) == 17);
    for (bool counted : {false, true}) {
        auto hash = counted ? vehicle_lights : wind_boundary;
        check(cache_kind(hash, 17, false) == 17 && cache_kind(hash, 17, true) != 17, "stage cache isolation");
        auto w = fixture(counted, false);
        auto old = w;
        check(!simplify_vote(1234, w) && w == old, "unrelated program");
        check(simplify_vote(hash, w), "expected loop");
        check(w.size() == old.size() + (counted ? 5 : 0), "module length");
        check(w[w.size() - 6] == (counted ? 40 : 17), "vote source");
        check(!simplify_vote(hash, w), "idempotence");
        auto truncated = old;
        truncated.pop_back();
        for (auto invalid : {fixture(counted, true), truncated}) {
            auto copy = invalid;
            check(!simplify_vote(hash, invalid) && invalid == copy, "unrecognized input unchanged");
        }
        emit(old, OpGroupNonUniformAny, {2, 30, 4, 7});
        check(!simplify_vote(hash, old), "ambiguous vote");
    }
    water_test();
    std::puts("PASS: RTX selection, full and small BAR, cache partition, three loop rewrites");
}
