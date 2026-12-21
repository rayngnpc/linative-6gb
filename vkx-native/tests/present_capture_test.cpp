#include "gfx/present_capture.h"
#include <array>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %d %s\n", __LINE__, #x); return 1; } } while (0)

int main() {
    namespace fs = std::filesystem;
    using namespace std::chrono_literals;
    std::string pattern = (fs::temp_directory_path() / "vkx-times-XXXXXX").string();
    CHECK(mkdtemp(pattern.data()));
    const fs::path dir(pattern);
    host::gfx::PresentCapture capture;
    capture.present(9, 1920, 1080, false);
    CHECK(fs::is_empty(dir));
    capture.toggle(pattern);
    // Put the writer to sleep before the exact-count checks. Present deliberately
    // drops a sample rather than wait if the writer holds the lock.
    std::this_thread::sleep_for(5ms);
    capture.present(10, 1920, 1080, false, 500, 60);
    capture.present(11, 1920, 1080, true);
    capture.present(11, 1920, 1080, false);
    capture.toggle(pattern);
    CHECK(!capture.active());
    capture.stop(); // join the asynchronous writer before looking for its output
    const auto path = fs::directory_iterator(dir)->path();
    CHECK(path.extension() == ".csv");
    std::ifstream in(path);
    std::string line;
    CHECK(std::getline(in, line) && line == "elapsed_us,frame,width,height,generated,acquire_ns,present_ns,dropped,"
                                            "system_us,cpu_us,peak_rss_kib,major_faults,available_kib");
    for (auto want : {",10,1920,1080,0,500,60,", ",11,1920,1080,1,0,0,", ",11,1920,1080,0,0,0,"})
        CHECK(std::getline(in, line) && line.find(want) != std::string::npos);
    CHECK(!line.ends_with(",")); // last system sample
    CHECK(!std::getline(in, line));

    capture.toggle(pattern, 30ms);
    capture.present(12, 1920, 1080, false);
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (capture.active() && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
    CHECK(!capture.active());
    capture.stop();
    CHECK(std::distance(fs::directory_iterator(dir), fs::directory_iterator{}) == 2);

    const auto history = dir / "history";
    capture.enable_history(history);
    CHECK(!capture.active());
    std::this_thread::sleep_for(5ms);
    capture.present(13, 1280, 720, true);
    capture.toggle(history);
    std::this_thread::sleep_for(5ms);
    capture.present(14, 1280, 720, false, 100, 200);
    capture.toggle(history);
    CHECK(!capture.active());
    std::this_thread::sleep_for(5ms);
    capture.present(15, 1280, 720, false);
    // Ordinary exit can skip destructors. History must also appear before stop().
    auto ready = std::chrono::steady_clock::now() + 3s;
    fs::path ring, csv;
    while (std::chrono::steady_clock::now() < ready) {
        std::this_thread::sleep_for(10ms);
        if (!fs::exists(history)) continue;
        for (const auto& entry : fs::directory_iterator(history)) {
            if (entry.path().extension() == ".ring") ring = entry.path();
            if (entry.path().extension() == ".csv") csv = entry.path();
        }
        if (!ring.empty() && fs::file_size(ring) >= 104 && !csv.empty()) break;
    }
    CHECK(!ring.empty() && !csv.empty());
    CHECK(fs::file_size(ring) == 8 + 3 * 32);
    std::ifstream data(ring, std::ios::binary);
    char magic[8];
    CHECK(data.read(magic, 8) && std::string(magic, 8) == "VKXRING1");
    for (unsigned frame = 13; frame <= 15; ++frame) {
        std::array<uint64_t, 4> record{};
        CHECK(data.read(reinterpret_cast<char*>(record.data()), sizeof record));
        CHECK(record[1] == frame && record[2] == (1280ull | (720ull << 32)));
        CHECK(uint32_t(record[3]) == (frame == 13));
    }
    // A replacement at the same path must not be overwritten on the next flush.
    fs::rename(ring, history / "moved.ring");
    std::ofstream(ring) << "keep";
    capture.present(16, 1280, 720, false);
    capture.stop();
    CHECK(fs::file_size(ring) == 4 && fs::file_size(history / "moved.ring") == 8 + 4 * 32);

    const auto full = dir / "full";
    fs::create_directory(full);
    for (int i = 0; i < 16; ++i) std::ofstream(full / ("vkx-" + std::to_string(i) + ".ring")) << "keep";
    fs::create_symlink(path, full / "vkx-link.ring");
    capture.enable_history(full);
    capture.toggle(full);
    for (unsigned i = 0; i < 40000 && capture.active(); ++i)
        capture.present(i, 1280, 720, false);
    CHECK(!capture.active());
    capture.stop();
    CHECK(std::distance(fs::directory_iterator(full), fs::directory_iterator{}) == 18);
    unsigned rows = 0;
    for (const auto& entry : fs::directory_iterator(full)) {
        if (entry.path().extension() != ".csv") continue;
        std::ifstream manual(entry.path());
        while (std::getline(manual, line)) ++rows;
    }
    CHECK(rows == 1 + 32768);
    CHECK(fs::is_symlink(full / "vkx-link.ring"));
    for (int i = 0; i < 16; ++i) CHECK(fs::file_size(full / ("vkx-" + std::to_string(i) + ".ring")) == 4);
    std::printf("PASS: %s\n", path.c_str());
    fs::remove_all(dir); // private mkdtemp test fixture, including our symlink
}
