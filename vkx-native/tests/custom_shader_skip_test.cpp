// The custom shaders vkx skips (shader_overrides.cpp kSkippedCustomShaders) stay out of a loaded folder; the rest load.
#include "gfx/shader_overrides.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>

namespace {

void write_spirv(const std::filesystem::path& p) {
    const uint32_t words[5] = {0x07230203u, 0x00010000u, 0u, 1u, 0u};
    std::ofstream(p, std::ios::binary).write(reinterpret_cast<const char*>(words), sizeof words);
}

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

} // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("vkx-skip-test-" + std::to_string(::getpid()));
    fs::create_directories(dir);
    write_spirv(dir / "0123456789abcdef.spv");
    write_spirv(dir / "ed8597baadeba26c.spv");
    write_spirv(dir / "5eb35d75c2e99103.spv");
    const auto all = host::gfx::load_shader_overrides(dir.string());
    const auto& st = all.stages;
    check(st.count(0x0123456789abcdefull) == 1 && !st.at(0x0123456789abcdefull).builtin, "an ordinary custom shader loads");
    check(st.count(0xed8597baadeba26cull) == 0, "the glass pixel shader is skipped");
    check(st.count(0x5eb35d75c2e99103ull) == 0, "the glass vertex shader is skipped");
    // A vertex and a compute entry point in separate files, plus the header-only file above.
    auto entry = [&](const char* name, uint32_t model) {
        const uint32_t words[] = {0x07230203u, 0x00010000u, 0, 2, 0, (5u << 16) | 15u, model, 1, 0x6e69616du, 0};
        std::ofstream(dir / name, std::ios::binary).write(reinterpret_cast<const char*>(words), sizeof words);
    };
    entry("1111111111111111.spv", 0);
    entry("2222222222222222.spv", 5);
    const auto full = host::gfx::load_shader_overrides(dir.string());
    const auto mixed = host::gfx::load_shader_overrides(dir.string(), false, true);
    check(mixed.stages.count(0x2222222222222222ull) && !mixed.stages.count(0x1111111111111111ull) &&
          !mixed.stages.count(0x0123456789abcdefull), "mixed keeps only compute entries");
    check(mixed.external_digest && full.external_digest != mixed.external_digest, "mixed has a distinct cache identity");
    fs::remove(dir / "0123456789abcdef.spv");
    fs::remove(dir / "1111111111111111.spv");
    check(host::gfx::load_shader_overrides(dir.string()).external_digest == mixed.external_digest,
          "the same compute subset on disk has the same digest");
    fs::remove(dir / "2222222222222222.spv");
    const auto only_glass = host::gfx::load_shader_overrides(dir.string());
    check(only_glass.external_digest == 0, "a folder of skipped shaders only has no external digest");
    check(all.external_digest != 0, "the ordinary one counts in the digest");
    fs::remove_all(dir);
    if (failures)
        return 1;
    std::puts("custom_shader_skip_test: ok");
    return 0;
}
