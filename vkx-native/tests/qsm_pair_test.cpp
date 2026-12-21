// Translator::translate_qsm_pair against two translate() calls. Without fixtures: refusals made before translation
// (a damaged container, a missing payload) come out of the pair exactly as out of the two calls. With a folder of
// title containers (argv[1], or VKX_QSM_PAIR_FIXTURES: <hash>.dxbc files kept outside every repository, e.g. from
// vkx_census --dump), every pixel program in it: plain, dual-source and quad-sample-mask outputs equal field by field.
#include "app/translation_offline.h"
#include "xlat/translator.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace xo = vkx::xlat_offline;

namespace {
int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what.c_str());
        ++failures;
    }
}
bool same(const xlat::Output& a, const xlat::Output& b) {
    return a.spirv == b.spirv && a.key[0] == b.key[0] && a.key[1] == b.key[1] && a.instructions == b.instructions &&
           a.refusal.reason == b.refusal.reason && a.refusal.offset == b.refusal.offset &&
           a.refusal.text == b.refusal.text && a.refusal.detail == b.refusal.detail && a.desc == b.desc;
}
void refusal_case(const char* name, std::vector<uint8_t> bytes, uint32_t payload) {
    xlat::Translator tr;
    xlat::Input in;
    in.container = bytes;
    in.payload = payload;
    xlat::Input q = in;
    q.quad_sample_mask = true;
    xlat::Output s, sq, p, pq;
    const bool s_ok = tr.translate(in, s), sq_ok = tr.translate(q, sq);
    bool pq_ok = true;
    const bool p_ok = tr.translate_qsm_pair(in, p, pq, pq_ok);
    expect(!s_ok && !p_ok && s_ok == p_ok && sq_ok == pq_ok, std::string(name) + ": results");
    expect(same(s, p), std::string(name) + ": plain output");
    expect(same(sq, pq), std::string(name) + ": quad-sample-mask output");
    // already a quad-sample-mask input: two plain translations
    xlat::Output a, b;
    bool b_ok = true;
    tr.translate_qsm_pair(q, a, b, b_ok);
    expect(same(a, sq) && same(b, sq), std::string(name) + ": a quad-sample-mask input");
}
} // namespace

int main(int argc, char** argv) {
    refusal_case("empty", {}, 0);
    refusal_case("not a container", std::vector<uint8_t>(64, 0x5a), 0);
    std::string dir = argc > 1 ? argv[1] : "";
    if (dir.empty())
        if (const char* e = std::getenv("VKX_QSM_PAIR_FIXTURES"))
            dir = e;
    size_t files = 0, pixel = 0, compared = 0;
    if (!dir.empty() && std::filesystem::is_directory(dir)) {
        for (const auto& e : std::filesystem::directory_iterator(dir)) {
            if (e.path().extension() != ".dxbc")
                continue;
            std::ifstream f(e.path(), std::ios::binary);
            const std::vector<uint8_t> c((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            const uint64_t h = std::strtoull(e.path().stem().c_str(), nullptr, 16);
            ++files;
            for (const xo::DeviceProfile* prof : {&xo::nvidia_profile(), &xo::portable_profile()}) {
                const xo::QsmPairCheck r = xo::qsm_pair_check(c, h, 0, *prof, 0, true, unsigned(files));
                if (!r.pixel)
                    continue;
                ++pixel;
                compared += r.compared;
                expect(r.compared == r.identical,
                       e.path().filename().string() + " (" + prof->name + "): " + r.first_diff);
            }
        }
    }
    if (failures)
        return 1;
    std::printf("qsm_pair_test: ok (%zu fixture files, %zu pixel profile runs, %zu input pairs)\n", files, pixel,
                compared);
    return 0;
}
