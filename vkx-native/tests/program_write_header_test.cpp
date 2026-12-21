// program_writes.txt keeps its facts only for the translator that wrote them.
#include "gfx/program_write_header.h"

#include <cstdio>

using host::gfx::program_write_header;
using host::gfx::program_write_header_matches;

namespace {
int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}
} // namespace

int main() {
    const std::string id = "xlat-86-c98aacaf702663e1";
    expect(program_write_header(id) == "# translator xlat-86-c98aacaf702663e1\n", "header text");
    expect(program_write_header_matches(program_write_header(id).c_str(), id), "same translator keeps the facts");
    expect(!program_write_header_matches("# translator xlat-86-0123456789abcdef\n", id), "new digest starts again");
    expect(!program_write_header_matches("# translator xlat-86-c98aacaf702663e1-rt\n", id), "other options start again");
    expect(!program_write_header_matches("# translator xlat-86-c98aacaf702663e1", id), "a cut-off header starts again");
    expect(!program_write_header_matches("0004778ef9715cda 2\n", id), "a file from before the header starts again");
    expect(!program_write_header_matches(nullptr, id), "an empty file starts again");
    expect(!program_write_header_matches(program_write_header("").c_str(), ""), "no identity keeps nothing");
    const std::string pack = id + "-ov-00112233445566778899";
    expect(!program_write_header_matches(program_write_header(id).c_str(), pack), "a custom pack starts again");
    if (failures)
        return 1;
    std::puts("program_write_header_test: ok");
    return 0;
}
