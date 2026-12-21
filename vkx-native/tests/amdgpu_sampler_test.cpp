// The amdgpu sampler (gfx/memory/amdgpu_sampler.h) without a card: the fdinfo parser on fixtures written the way
// amdgpu prints them (kernel 7.3), the eviction figure and its fallbacks, the card's sysfs directory found among two
// cards by PCI address, the DRM descriptors found by one scan and kept, the 250 ms rate limit, and CardMemory reporting
// the figures without steering on them until set_amdgpu_steer(true).
#include "gfx/memory/amdgpu_sampler.h"
#include "gfx/memory/card_memory.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>

using namespace host::gfx::memory;
namespace fs = std::filesystem;

#define CHECK(x)                                                                                                       \
    do {                                                                                                               \
        if (!(x)) {                                                                                                    \
            std::fprintf(stderr, "FAIL %d %s\n", __LINE__, #x);                                                        \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

namespace {

constexpr uint64_t KiB = 1ull << 10, MiB = 1ull << 20, GiB = 1ull << 30;
constexpr uint64_t kMs = 1'000'000ull;

// A DRM client of this process the way amdgpu prints it, sizes as given (drm-memory-gtt keeps the kernel's odd blank).
std::string fdinfo(const char* pdev, unsigned client, const char* total_vram, const char* resident_vram,
                   const char* evicted, const char* driver = "amdgpu") {
    std::string s = "pos:\t0\nflags:\t02100002\nmnt_id:\t41\nino:\t1460\n";
    s += std::string("drm-driver:\t") + driver + "\n";
    s += "drm-client-id:\t" + std::to_string(client) + "\n";
    s += std::string("drm-pdev:\t") + pdev + "\n";
    s += "pasid:\t140\n"
         "drm-total-cpu:\t0\ndrm-shared-cpu:\t0\ndrm-resident-cpu:\t0\ndrm-purgeable-cpu:\t0\n"
         "drm-total-gtt:\t2 MiB\ndrm-shared-gtt:\t0\ndrm-resident-gtt:\t2 MiB\ndrm-purgeable-gtt:\t0\n";
    if (total_vram)
        s += std::string("drm-total-vram:\t") + total_vram + "\n";
    s += "drm-shared-vram:\t0\n";
    if (resident_vram)
        s += std::string("drm-resident-vram:\t") + resident_vram + "\n";
    s += "drm-purgeable-vram:\t0\ndrm-total-gds:\t0\ndrm-resident-gds:\t0\n"
         "drm-memory-vram:\t12 KiB\ndrm-memory-gtt: \t2048 KiB\ndrm-memory-cpu: \t0 KiB\n";
    if (evicted)
        s += std::string("amd-evicted-vram:\t") + evicted + "\n";
    s += "amd-requested-vram:\t12 KiB\namd-requested-gtt:\t2048 KiB\n";
    return s;
}

void write(const fs::path& p, const std::string& text) {
    std::ofstream f(p, std::ios::trunc);
    f << text;
}

bool parse_size_ok(const char* s, uint64_t want) {
    const auto v = amdgpu::parse_size(s);
    return v && *v == want;
}

void test_sizes() {
    CHECK(parse_size_ok("0", 0));
    CHECK(parse_size_ok("4096", 4096));
    CHECK(parse_size_ok("12 KiB", 12 * KiB));
    CHECK(parse_size_ok(" 2 MiB ", 2 * MiB));
    CHECK(parse_size_ok("3 GiB", 3 * GiB));
    CHECK(!amdgpu::parse_size(""));
    CHECK(!amdgpu::parse_size("KiB"));
    CHECK(!amdgpu::parse_size("12 kB"));
    CHECK(!amdgpu::parse_size("-4 KiB"));
    CHECK(!amdgpu::parse_size("18446744073709551616"));         // 2^64
    CHECK(!amdgpu::parse_size("18014398509481984 KiB"));        // 2^54 KiB = 2^64 bytes
    CHECK(parse_size_ok("18014398509481980 KiB", 0ull - 4096)); // fits, but far past INT64_MAX
}

void test_parse_and_evicted() {
    // A Discord-like client: nothing evicted, every field present.
    amdgpu::Fdinfo f = amdgpu::parse_fdinfo(fdinfo("0000:05:00.0", 512, "12 KiB", "12 KiB", "0 KiB"));
    CHECK(f.driver == "amdgpu" && f.pdev == "0000:05:00.0" && f.client_id && *f.client_id == 512);
    CHECK(f.total_vram && *f.total_vram == 12 * KiB && f.resident_vram && *f.resident_vram == 12 * KiB);
    CHECK(f.total_gtt && *f.total_gtt == 2 * MiB && f.resident_gtt && *f.resident_gtt == 2 * MiB);
    auto e = amdgpu::evicted_of(f);
    CHECK(e.bytes == 0 && e.from == amdgpu::EvictedFrom::Field);

    // Under pressure: 9 GiB wanted in VRAM, 7.5 GiB there, the kernel counts 1.5 GiB evicted.
    f = amdgpu::parse_fdinfo(fdinfo("0000:05:00.0", 77, "9216 MiB", "7680 MiB", "1572864 KiB"));
    e = amdgpu::evicted_of(f);
    CHECK(e.bytes == 1536 * MiB && e.from == amdgpu::EvictedFrom::Field);

    // Kernel 7.3: the count went below zero and printed unsigned. Near 2^64 bytes: rejected, total less resident.
    f = amdgpu::parse_fdinfo(fdinfo("0000:05:00.0", 77, "9216 MiB", "9200 MiB", "18014398509481980 KiB"));
    CHECK(f.evicted_vram && *f.evicted_vram > uint64_t(INT64_MAX));
    e = amdgpu::evicted_of(f);
    CHECK(e.bytes == 16 * MiB && e.from == amdgpu::EvictedFrom::TotalResident);
    // ... wrapped so far its bytes overflow 64 bits: the parser drops it, same fallback.
    f = amdgpu::parse_fdinfo(fdinfo("0000:05:00.0", 77, "9216 MiB", "9216 MiB", "18446744073709551615 KiB"));
    CHECK(!f.evicted_vram);
    e = amdgpu::evicted_of(f);
    CHECK(e.bytes == 0 && e.from == amdgpu::EvictedFrom::TotalResident);
    // ... or a value past drm-total-vram, which it is a part of.
    f = amdgpu::parse_fdinfo(fdinfo("0000:05:00.0", 77, "1 GiB", "768 MiB", "2 GiB"));
    e = amdgpu::evicted_of(f);
    CHECK(e.bytes == 256 * MiB && e.from == amdgpu::EvictedFrom::TotalResident);

    // Older kernels without amd-evicted-vram.
    f = amdgpu::parse_fdinfo(fdinfo("0000:05:00.0", 77, "4 GiB", "3 GiB", nullptr));
    e = amdgpu::evicted_of(f);
    CHECK(e.bytes == 1 * GiB && e.from == amdgpu::EvictedFrom::TotalResident);
    // Resident above total (buffers in VRAM that prefer GTT): floored at 0.
    f = amdgpu::parse_fdinfo(fdinfo("0000:05:00.0", 77, "1 GiB", "2 GiB", nullptr));
    CHECK(amdgpu::evicted_of(f).bytes == 0);
    // Nothing to go on.
    f = amdgpu::parse_fdinfo(fdinfo("0000:05:00.0", 77, nullptr, nullptr, nullptr));
    e = amdgpu::evicted_of(f);
    CHECK(e.bytes == 0 && e.from == amdgpu::EvictedFrom::None);

    // Not a DRM file at all (an eventfd), and garbage lines.
    f = amdgpu::parse_fdinfo("pos:\t0\nflags:\t02\nmnt_id:\t15\nino:\t2061\neventfd-count:  0\neventfd-id: 3\n");
    CHECK(f.driver.empty() && !f.client_id && !f.total_vram);
    f = amdgpu::parse_fdinfo("no colon here\n:\ndrm-driver:\tamdgpu");
    CHECK(f.driver == "amdgpu");
}

void test_gtt_deficit() {
    amdgpu::Sample s;
    CHECK(amdgpu::gtt_deficit(s) == 0); // no sample
    s.valid = true;
    s.gtt_total = 100002623488ull; // the test machine's 93 GiB
    s.gtt_used = 195219456;
    CHECK(amdgpu::gtt_deficit(s) == 0);
    s.gtt_used = 12288 * MiB + 5 * MiB; // past the 12 GiB cap
    CHECK(amdgpu::gtt_deficit(s) == 5 * MiB);
    s.gtt_total = 16 * GiB; // small GTT: 4 GiB kept free
    s.gtt_used = 13 * GiB;
    CHECK(amdgpu::gtt_deficit(s) == 1 * GiB);
    s.gtt_total = 24 * GiB; // larger: 3 GiB kept free, 12 GiB cap wins here
    s.gtt_used = 22 * GiB;
    CHECK(amdgpu::gtt_deficit(s) == 22 * GiB - 12288 * MiB);
    s.gtt_used = 4 * GiB;
    CHECK(amdgpu::gtt_deficit(s) == 0);
}

struct Fixture {
    fs::path root, sys, fdinfo_dir;
    Fixture() {
        char tmpl[] = "/tmp/vkx_amdgpu_sampler_XXXXXX";
        const char* d = ::mkdtemp(tmpl);
        CHECK(d != nullptr);
        root = d;
        sys = root / "sys_class_drm";
        fdinfo_dir = root / "fdinfo";
        fs::create_directories(fdinfo_dir);
        // Two cards: an NVIDIA one first (no mem_info files) and the Radeon behind a PCIe switch.
        const fs::path nv = root / "devices/pci0000:00/0000:00:01.1/0000:01:00.0";
        const fs::path amd = root / "devices/pci0000:00/0000:00:01.4/0000:03:00.0/0000:04:00.0/0000:05:00.0";
        fs::create_directories(nv);
        fs::create_directories(amd);
        for (const char* c : {"card1", "card1-DP-1", "card2", "renderD128"})
            fs::create_directories(sys / c);
        fs::create_directory_symlink(amd, sys / "card1/device");
        fs::create_directory_symlink(amd, sys / "card1-DP-1/device");
        fs::create_directory_symlink(amd, sys / "renderD128/device");
        fs::create_directory_symlink(nv, sys / "card2/device");
        write(amd / "mem_info_vram_used", "397750272\n");
        write(amd / "mem_info_vram_total", "17095983104\n");
        write(amd / "mem_info_gtt_used", "195219456\n");
        write(amd / "mem_info_gtt_total", "100002623488\n");
        write(amd / "mem_info_vis_vram_used", "397750272\n");
        amd_dir = amd;
        // This process's files: stdin, an eventfd, the render node twice (dup: one client), the primary node for WSI
        // (a second client), and a render node of the other card.
        write(fdinfo_dir / "0", "pos:\t0\nflags:\t0100002\nmnt_id:\t26\nino:\t6\ntty-index:\t0\n");
        write(fdinfo_dir / "3", "pos:\t0\nflags:\t02\nmnt_id:\t15\nino:\t2061\neventfd-count:  0\neventfd-id: 3\n");
        write(fdinfo_dir / "7", fdinfo("0000:05:00.0", 900, "6 GiB", "5 GiB", "1048576 KiB"));
        write(fdinfo_dir / "8", fdinfo("0000:05:00.0", 900, "6 GiB", "5 GiB", "1048576 KiB"));
        write(fdinfo_dir / "9", fdinfo("0000:05:00.0", 901, "64 MiB", "64 MiB", "0 KiB"));
        write(fdinfo_dir / "11", fdinfo("0000:01:00.0", 5, "1 GiB", "0", "1 GiB"));
        write(fdinfo_dir / "12", fdinfo("0000:01:00.0", 6, nullptr, nullptr, nullptr, "nvidia-drm"));
    }
    ~Fixture() {
        std::error_code ec;
        fs::remove_all(root, ec);
    }
    amdgpu::Sampler::Paths paths() const { return {sys.string(), fdinfo_dir.string(), ""}; }
    fs::path amd_dir;
};

void test_sampler() {
    Fixture fx;
    amdgpu::Sampler s;
    CHECK(!s.open("0000:09:00.0", fx.paths())); // no such card
    CHECK(!s.open("0000:01:00.0", fx.paths())); // the NVIDIA card: no amdgpu mem_info files
    CHECK(s.open("0000:05:00.0", fx.paths()));
    CHECK(fs::equivalent(s.device_dir(), fx.amd_dir));

    uint64_t t = 1000 * kMs;
    amdgpu::Sample a = s.sample(t);
    CHECK(a.valid && a.vram_used == 397750272ull && a.vram_total == 17095983104ull);
    CHECK(a.gtt_used == 195219456ull && a.gtt_total == 100002623488ull);
    CHECK(a.clients == 2); // fd 7 and 8 are one client, fd 9 another; fd 11 and 12 are another card
    CHECK(a.evicted == 1 * GiB && a.evicted_from == amdgpu::EvictedFrom::Field);
    CHECK(a.proc_total_vram == 6 * GiB + 64 * MiB && a.proc_resident_vram == 5 * GiB + 64 * MiB);
    CHECK(s.full_scans() == 1 && s.reads() == 1);
    CHECK((s.kept_fds() == std::vector<int>{7, 9}));

    // Rate limit: within 250 ms the same sample, no file read.
    write(fx.fdinfo_dir / "7", fdinfo("0000:05:00.0", 900, "6 GiB", "4 GiB", "2097152 KiB"));
    write(fx.amd_dir / "mem_info_gtt_used", "2147483648\n");
    amdgpu::Sample b = s.sample(t + 100 * kMs);
    CHECK(b.t_ns == a.t_ns && b.evicted == 1 * GiB && s.reads() == 1);
    b = s.sample(t + 249 * kMs);
    CHECK(b.t_ns == a.t_ns && s.reads() == 1);
    b = s.sample(t + 250 * kMs);
    CHECK(b.t_ns == t + 250 * kMs && b.evicted == 2 * GiB && b.gtt_used == 2 * GiB && s.reads() == 2);
    CHECK(s.full_scans() == 1); // kept descriptors reread, no scan
    t += 250 * kMs;

    // The kernel's count wrapped on fd 7: that client falls back to total less resident.
    write(fx.fdinfo_dir / "7", fdinfo("0000:05:00.0", 900, "6 GiB", "5632 MiB", "18014398509481980 KiB"));
    t += 300 * kMs;
    b = s.sample(t);
    CHECK(b.evicted == 512 * MiB && b.evicted_from == amdgpu::EvictedFrom::TotalResident);

    // fd 9 closed and its number reused by a non-DRM file: an immediate rescan finds what is left.
    write(fx.fdinfo_dir / "9", "pos:\t0\nflags:\t02\nmnt_id:\t15\nino:\t2062\n");
    t += 300 * kMs;
    b = s.sample(t);
    CHECK(s.full_scans() == 2 && b.clients == 1 && (s.kept_fds() == std::vector<int>{7}));

    // A client opened later (fd 20) waits for the periodic rescan (30 s with descriptors kept).
    write(fx.fdinfo_dir / "20", fdinfo("0000:05:00.0", 950, "256 MiB", "128 MiB", "131072 KiB"));
    t += 300 * kMs;
    CHECK(s.sample(t).clients == 1 && s.full_scans() == 2);
    t += amdgpu::Sampler::kRescanNs;
    b = s.sample(t);
    CHECK(s.full_scans() == 3 && b.clients == 2 && b.evicted == 512 * MiB + 128 * MiB);

    // The sysfs files gone (card unbound): no sample.
    fs::remove(fx.amd_dir / "mem_info_gtt_used");
    t += 300 * kMs;
    CHECK(!s.sample(t).valid);
}

void test_sampler_none_kept() {
    // No DRM descriptor of the card yet: scans repeat every 2 s, not on every sample.
    Fixture fx;
    for (const char* n : {"7", "8", "9"})
        fs::remove(fx.fdinfo_dir / n);
    amdgpu::Sampler s;
    CHECK(s.open("0000:05:00.0", fx.paths()));
    uint64_t t = 5000 * kMs;
    CHECK(s.sample(t).clients == 0 && s.full_scans() == 1);
    for (int i = 1; i <= 7; ++i)
        CHECK(s.sample(t + uint64_t(i) * 250 * kMs).clients == 0);
    CHECK(s.reads() == 8 && s.full_scans() == 1);
    write(fx.fdinfo_dir / "7", fdinfo("0000:05:00.0", 900, "1 GiB", "1 GiB", "0 KiB"));
    CHECK(s.sample(t + amdgpu::Sampler::kRescanEmptyNs).clients == 1 && s.full_scans() == 2);
}

void test_card_memory_gate() {
    // CardMemory on a resident-usage driver whose heapUsage covers our bytes (RADV: it counts allocations), so the
    // driver's figures alone show nothing paged out; the kernel says 1 GiB is evicted.
    Fixture fx;
    auto s = std::make_unique<amdgpu::Sampler>();
    CHECK(s->open("0000:05:00.0", fx.paths()));
    CardMemory card;
    card.set_clock_for_test(10'000 * kMs);
    card.set_amdgpu_sampler_for_test(std::move(s));
    card.set_heap_probe_for_test([] { return std::pair<uint64_t, uint64_t>{8 * GiB, 15 * GiB}; });
    card.set_card_bytes_offset_for_test(6 * GiB);
    CardMemory::Ledger l = card.ledger();
    CHECK(l.amd.valid && l.amd.evicted == 1 * GiB && !l.amd_steer);
    CHECK(l.paged_out() == 1 * GiB); // the HUD's figure
    CHECK(l.not_resident() == 0);    // what steers: unchanged while the switch is off
    CHECK(l.gtt_deficit() == 0 && l.steer_short() == 0);
    CHECK(!card.under_pressure_hint());

    card.set_amdgpu_steer(true);
    card.set_clock_for_test(10'300 * kMs);
    l = card.ledger();
    CHECK(l.amd_steer && l.not_resident() == 1 * GiB && l.steer_short() == 1 * GiB);
    CHECK(card.under_pressure_hint());

    // GTT past the 12 GiB cap counts as short with the switch on.
    write(fx.amd_dir / "mem_info_gtt_used", std::to_string(12288 * MiB + 2 * GiB) + "\n");
    card.set_clock_for_test(10'600 * kMs);
    l = card.ledger();
    CHECK(l.gtt_deficit() == 2 * GiB && l.steer_short() == 2 * GiB);
    card.set_amdgpu_steer(false);
    l = card.ledger();
    CHECK(l.gtt_deficit() == 0 && l.steer_short() == 0 && l.paged_out() == 1 * GiB);

    // not_resident_of: the eviction count is taken only up to our own bytes.
    CardMemory::HeapSample h{8 * GiB, 15 * GiB, true, 15 * GiB};
    CHECK(CardMemory::not_resident_of(h, 6 * GiB, 0, false, true) == 0);
    CHECK(CardMemory::not_resident_of(h, 6 * GiB, 0, false, true, 9 * GiB) == 6 * GiB);
    CHECK(CardMemory::not_resident_of(h, 6 * GiB, 512 * MiB, false, true, 1 * GiB) == 512 * MiB);
    card.set_heap_probe_for_test({});
}

} // namespace

int main() {
    test_sizes();
    test_parse_and_evicted();
    test_gtt_deficit();
    test_sampler();
    test_sampler_none_kept();
    test_card_memory_gate();
    std::printf("amdgpu_sampler_test: ok\n");
    return 0;
}
