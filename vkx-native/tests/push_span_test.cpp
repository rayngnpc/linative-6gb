// changed_push_range must only ever return whole 8-byte words, so a 64-bit PUSH_ADDRESS table slot is
// never half-written (RTX 30/40 on NVIDIA 620/621 drivers fault on that).
#include "gfx/push_span.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using host::gfx::xlat_detail::changed_push_range;

namespace {
int failures = 0;

void expect(bool ok, const char* what, uint32_t begin, uint32_t end) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s: got [%u, %u)\n", what, begin, end);
        ++failures;
    }
}

template <size_t N> void put32(std::array<uint8_t, N>& b, uint32_t at, uint32_t v) { std::memcpy(b.data() + at, &v, 4); }
template <size_t N> void put64(std::array<uint8_t, N>& b, uint32_t at, uint64_t v) { std::memcpy(b.data() + at, &v, 8); }
} // namespace

int main() {
    // Low dword of every table slot (offsets 80..112 of the full push block) changes alone.
    for (uint32_t slot = 80; slot < 120; slot += 8) {
        std::array<uint8_t, 120> prior{}, cur{};
        put64(prior, slot, 0x0000000012340000ull);
        cur = prior;
        put32(cur, slot, 0x12350000u);
        const auto r = changed_push_range(cur.data(), prior.data(), 120, 120);
        expect(r.begin == slot && r.end == slot + 8, "low dword of a table slot", r.begin, r.end);
    }
    // High dword alone (address crosses a 4 GiB boundary).
    for (uint32_t slot = 80; slot < 120; slot += 8) {
        std::array<uint8_t, 120> prior{}, cur{};
        put64(prior, slot, 0x00000000ffff0000ull);
        cur = prior;
        put32(cur, slot + 4, 1u);
        const auto r = changed_push_range(cur.data(), prior.data(), 120, 120);
        expect(r.begin == slot && r.end == slot + 8, "high dword of a table slot", r.begin, r.end);
    }
    // A root argument dword and a table slot both change: one range covering whole words.
    {
        std::array<uint8_t, 120> prior{}, cur{};
        put64(prior, 80, 0x0000000014000000ull);
        cur = prior;
        put32(cur, 20, 7u);
        put32(cur, 80, 0x14001000u);
        const auto r = changed_push_range(cur.data(), prior.data(), 120, 120);
        expect(r.begin == 16 && r.end == 88, "argument plus table slot", r.begin, r.end);
    }
    // Spans that start inside the block (dispatch at 64, tables at 80) are relative and stay word-sized.
    {
        std::array<uint8_t, 56> prior{}, cur{};
        cur = prior;
        put32(cur, 16 + 8 + 4, 9u); // high dword of table slot 1 in the dispatch+tables span
        const auto r = changed_push_range(cur.data(), prior.data(), 56, 56);
        expect(r.begin == 24 && r.end == 32, "dispatch+tables span", r.begin, r.end);
    }
    // Nothing changed: empty range at the end of the comparable bytes.
    {
        std::array<uint8_t, 120> prior{}, cur{};
        const auto r = changed_push_range(cur.data(), prior.data(), 120, 120);
        expect(r.begin == 120 && r.end == 120, "unchanged", r.begin, r.end);
    }
    // Bytes beyond the known prior are always written.
    {
        std::array<uint8_t, 152> prior{}, cur{};
        const auto r = changed_push_range(cur.data(), prior.data(), 152, 120);
        expect(r.begin == 120 && r.end == 152, "unknown suffix", r.begin, r.end);
    }
    // Every result on random data is whole words.
    {
        uint32_t seed = 12345;
        auto next = [&] { return seed = seed * 1664525u + 1013904223u; };
        for (int i = 0; i < 20000; ++i) {
            std::array<uint8_t, 152> prior{}, cur{};
            for (auto& b : prior)
                b = uint8_t(next() >> 24);
            cur = prior;
            for (uint32_t n = next() % 4; n--;)
                cur[next() % 152] ^= uint8_t(1 + (next() >> 24) % 255);
            const uint32_t comparable = (next() % 20) * 8;
            const auto r = changed_push_range(cur.data(), prior.data(), 152, comparable);
            const bool words = r.begin % 8 == 0 && r.end % 8 == 0 && r.begin <= r.end && r.end <= 152;
            bool covers = true;
            for (uint32_t k = 0; k < 152; ++k)
                if ((k >= comparable || cur[k] != prior[k]) && (k < r.begin || k >= r.end))
                    covers = false;
            expect(words && covers, "random spans are whole words and cover every change", r.begin, r.end);
            if (failures)
                break;
        }
    }
    if (failures)
        return 1;
    std::puts("push_span_test: ok");
    return 0;
}
