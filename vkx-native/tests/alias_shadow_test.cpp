// The pipeline store's alias shadow check (VKX_ALIAS_SHADOW=1): held-aside aliases are not served, and each alias a
// fresh build puts is compared with the one held aside. Plus mix_code_patches: only programs a code patch record names
// key apart.
#include "gfx/pipeline_binary_store.h"
#include "gfx/d3d12_pipelines_internal.h"
#include "gfx/code_patches/code_patch_table.h"

#include <cstdio>
#include <filesystem>
#include <string>
#include <unistd.h>

using host::gfx::PipelineBinaryBlob;
using host::gfx::PipelineBinaryStore;
using host::gfx::StoreFingerprint;
using host::gfx::StoreKey;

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
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("vkx-alias-shadow-" + std::to_string(::getpid()));
    fs::remove_all(dir);
    fs::create_directories(dir);
    StoreFingerprint fp{};
    fp.vendor_id = 0x10de;
    const uint8_t sidecar[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    PipelineBinaryBlob blob;
    blob.key_size = 4;
    blob.data.assign(64, 0x5a);
    const StoreKey c1{0x1111, 0x2222}, c2{0x3333, 0x4444};
    const StoreKey a_same{0xa1, 0xa1}, a_moved{0xa2, 0xa2}, a_untouched{0xa3, 0xa3}, a_new{0xa4, 0xa4};
    {
        PipelineBinaryStore s;
        expect(s.open(dir.string(), fp), "a new store opens");
        expect(s.put(c1, sidecar, sizeof sidecar, {blob}) && s.put(c2, sidecar, sizeof sidecar, {blob}), "two contents");
        expect(s.put_alias(a_same, c1) && s.put_alias(a_moved, c1) && s.put_alias(a_untouched, c2), "three aliases");
        expect(!s.shadow_stats().on, "no shadow unless asked");
        s.close();
    }
    {
        PipelineBinaryStore s;
        s.set_shadow_for_test(true);
        expect(s.open(dir.string(), fp), "the store reopens shadowed");
        StoreKey target{};
        expect(!s.contains_alias(a_same) && !s.alias_target(a_same, target) && !s.ensure_alias(a_same, a_same),
               "held-aside aliases are not served");
        expect(s.contains(c1), "contents still are");
        expect(s.put_alias(a_same, c1), "a fresh build puts the same target");
        expect(s.put_alias(a_moved, c2), "a fresh build puts another target");
        expect(s.put_alias(a_moved, c1), "a second put of an alias");
        expect(s.put_alias(a_new, c2), "a fresh build puts an alias the store did not have");
        expect(s.contains_alias(a_same), "what this run put is served");
        const PipelineBinaryStore::ShadowStats st = s.shadow_stats();
        expect(st.on && st.held == 3, "three held aside");
        expect(st.checked == 2 && st.same == 1 && st.differ == 1, "one same, one differing (the first put decides)");
        expect(st.fresh == 1 && st.unchecked == 1, "one fresh, one never put again");
        expect(st.first_differ.size() == 1 && st.first_differ[0] == a_moved, "the differing alias is named");
        s.close();
    }
    fs::remove_all(dir);

    // mix_code_patches: a program no record names keys exactly as before; a named one keys apart, `hi` only.
    namespace pd = host::gfx::pipeline_detail;
    const uint64_t named = vkx_code_patches::records()[0].program;
    expect(pd::mix_code_patches(0x1234, named + 1) == 0x1234, "an unnamed program: hi unchanged");
    expect(pd::mix_code_patches(0x1234, 0) == 0x1234, "no program: hi unchanged");
    expect(pd::mix_code_patches(0x1234, named) != 0x1234, "a named program: hi moves");
    expect(pd::store_key_compute(named, 1200).lo == named, "lo keeps naming the program");

    if (failures)
        return 1;
    std::puts("alias_shadow_test: ok");
    return 0;
}
