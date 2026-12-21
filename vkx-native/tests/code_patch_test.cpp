// The translator's code fixes (translator/src/container.cpp, records in code_patches/code_patch_table.h): a fix
// changes only the program it names (its runtime hash), and only when the code and the words it replaces are the
// expected ones. code_patches::identity, the part of a program's keys the table decides: only named programs move. With a container path (the title's own bytes, kept outside every
// repository, e.g. vkx_census --only ... --dump DIR), also checks that parse_container() applies the fix to it.
#include "container.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {
int failures = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}

uint64_t fnv1a(const std::vector<uint8_t>& b) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (const uint8_t x : b)
        h = (h ^ x) * 0x100000001b3ull;
    return h;
}

uint32_t word(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
} // namespace

int main(int argc, char** argv) {
    // A made-up program of 64 bytes: two moves of 0 at 0x20 that a fix turns into moves of 1.
    std::vector<uint8_t> code(64);
    for (size_t i = 0; i < code.size(); i++)
        code[i] = uint8_t(i * 7 + 3);
    const uint32_t from[] = {0x7e0a0280u, 0x7e0c0280u}, to[] = {0x7e0a0281u, 0x7e0c0281u};
    std::memcpy(code.data() + 0x20, from, sizeof from);
    constexpr uint64_t kProgram = 0x0123456789abcdefull;
    const xlat::CodePatch fix{kProgram, code.size(), fnv1a(code), 0x20, from, to};

    std::vector<uint8_t> c = code;
    expect(!xlat::apply_code_patch(c, fix, kProgram + 1) && c == code, "the same code in a program it does not name");
    expect(xlat::apply_code_patch(c, fix, kProgram), "the named program is patched");
    expect(word(c.data() + 0x20) == to[0] && word(c.data() + 0x24) == to[1], "both words replaced");
    expect(std::memcmp(c.data(), code.data(), 0x20) == 0 && std::memcmp(c.data() + 0x28, code.data() + 0x28, 0x18) == 0,
           "nothing else changes");
    expect(!xlat::apply_code_patch(c, fix, kProgram), "a patched program is not patched again");

    c = code;
    c[5] ^= 1;
    expect(!xlat::apply_code_patch(c, fix, kProgram) && word(c.data() + 0x20) == from[0], "other code of that length");
    c = code;
    c.push_back(0);
    expect(!xlat::apply_code_patch(c, fix, kProgram), "another length");
    c = code;
    xlat::CodePatch wrong_from = fix;
    const uint32_t other[] = {0x7e0a0280u, 0x7e0c0282u};
    wrong_from.from = other;
    expect(!xlat::apply_code_patch(c, wrong_from, kProgram) && c == code, "words that are not the expected ones");
    xlat::CodePatch past_end = fix;
    past_end.at = 60;
    expect(!xlat::apply_code_patch(c, past_end, kProgram) && c == code, "a fix past the end of the code");

    // program_hash is the renderer's hash_shader_bytes: FNV-1a 64 of the bytes, then their length.
    {
        const uint8_t b[3] = {1, 2, 3};
        uint64_t h = 14695981039346656037ull;
        for (uint8_t x : b)
            h = (h ^ x) * 1099511628211ull;
        h = (h ^ 3u) * 1099511628211ull;
        expect(xlat::program_hash(b) == h, "program_hash is hash_shader_bytes");
    }

    // identity: what a program's keys take from the table. Only the programs a table names move, whatever else changes.
    {
        namespace cp = vkx_code_patches;
        const uint32_t to2[] = {0x7e0a0281u, 0x7e0c0283u};
        const cp::Record a{kProgram, 64, 0x11, 0x20, from, to};
        const cp::Record a_changed{kProgram, 64, 0x11, 0x20, from, to2};
        const cp::Record a2{kProgram, 64, 0x11, 0x28, from, to};
        const cp::Record b{kProgram + 1, 64, 0x22, 0x20, from, to};
        const cp::Record none[1] = {};
        const std::span<const cp::Record> empty(none, 0);
        const cp::Record t_a[] = {a}, t_ab[] = {a, b}, t_ba[] = {b, a}, t_b[] = {b}, t_changed[] = {a_changed, b};
        const cp::Record t_a_a2[] = {a, a2, b}, t_a2_a[] = {a2, a, b};
        expect(cp::identity(kProgram, empty) == 0 && cp::table_digest(empty) == 0, "an empty table names nothing");
        expect(cp::identity(kProgram, t_a) != 0, "a named program has an identity");
        expect(cp::identity(kProgram + 7, t_ab) == 0, "a program no record names keys as without a table");
        expect(cp::identity(kProgram, t_a) == cp::identity(kProgram, t_ab), "a record for another program: unchanged");
        expect(cp::identity(kProgram, t_ab) == cp::identity(kProgram, t_ba), "other programs' order: unchanged");
        expect(cp::identity(kProgram, t_changed) != cp::identity(kProgram, t_ab), "a changed record: changed");
        expect(cp::identity(kProgram, t_b) == 0, "a removed record: back to none");
        expect(cp::identity(kProgram + 1, t_b) == cp::identity(kProgram + 1, t_ab), "removing one leaves the other");
        expect(cp::identity(kProgram, t_a_a2) != cp::identity(kProgram, t_a), "a second record: changed");
        expect(cp::identity(kProgram, t_a_a2) != cp::identity(kProgram, t_a2_a), "its records' order: changed");
        expect(cp::table_digest(t_ab) != cp::table_digest(t_ba) && cp::table_digest(t_ab) != cp::table_digest(t_a) &&
                   cp::table_digest(t_changed) != cp::table_digest(t_ab),
               "the table digest follows every record");
        static_assert(cp::identity(0x5643409033317777ull) != 0, "the shipped record names CS_CalcChunkOffsets");
    }

    // The table: every fix inside its program, replacing as many words as it expects.
    for (const xlat::CodePatch& p : xlat::code_patches()) {
        expect(p.from.size() == p.to.size() && !p.to.empty(), "table: from and to agree");
        expect(p.at % 4 == 0 && p.at + 4 * p.to.size() <= p.len, "table: inside the program");
    }

    if (argc > 1) {
        std::ifstream in(argv[1], std::ios::binary);
        const std::vector<uint8_t> dxbc((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        xlat::Container ct;
        std::string why;
        expect(xlat::parse_container(dxbc, ct, why), "container parses");
        bool applied = false;
        for (const xlat::Fssm& f : ct.fssm)
            for (const xlat::CodePatch& p : xlat::code_patches())
                if (f.code.size() == p.len) {
                    bool all = true;
                    for (size_t k = 0; k < p.to.size(); k++)
                        all = all && word(f.code.data() + p.at + 4 * k) == p.to[k];
                    applied = applied || all;
                }
        expect(applied && ct.patches_applied == 1 && ct.patch_candidates == 1,
               "parse_container applies the fix to the title's program");
        // The same bytes under another name (one byte appended: another runtime hash) are left alone.
        std::vector<uint8_t> renamed = dxbc;
        renamed.push_back(0);
        xlat::Container other;
        expect(xlat::parse_container(renamed, other, why) && other.patch_candidates == 1 && other.patches_applied == 0,
               "the same code in a container no record names is left as it is");
        std::printf("container %s (program %016llx): fix %s\n", argv[1],
                    static_cast<unsigned long long>(xlat::program_hash(dxbc)), applied ? "applied" : "NOT applied");
    }

    if (failures)
        return 1;
    std::printf("code_patch_test: ok\n");
    return 0;
}
