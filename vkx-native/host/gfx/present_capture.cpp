#include "gfx/present_capture.h"
#include <algorithm>
#include <bit>
#include <cinttypes>
#include <cstdio>
#include <filesystem>
#include <fcntl.h>
#include <sys/resource.h>
#include <unistd.h>

namespace host::gfx {
namespace {
using namespace std::chrono_literals;
namespace fs = std::filesystem;
constexpr size_t MaxFrames = 32768, PendingFrames = 4096;
constexpr unsigned MaxHistories = 16;

uint64_t micros(std::chrono::steady_clock::duration d) {
    return std::chrono::duration_cast<std::chrono::microseconds>(d).count();
}

fs::path filename(const std::string& dir, const char* ext) {
    fs::create_directories(dir);
    const auto stamp = std::chrono::system_clock::now().time_since_epoch().count();
    return fs::path(dir) / ("vkx-" + std::to_string(stamp) + "-" + std::to_string(getpid()) + ext);
}

int create(const fs::path& path) {
    const int fd = open(path.c_str(), O_WRONLY | O_CLOEXEC | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
    if (fd < 0) throw std::system_error(errno, std::generic_category());
    return fd;
}
} // namespace

// A game quit may use _exit. Checkpoint once a second, writing only new and
// expired slots. Keep the original descriptor: never replace an existing path,
// rotate other sessions or unlink anything to make space. See performance.py.
class PresentCapture::RollingFile {
    int fd_ = -1;
    std::vector<uint64_t> times_;
    size_t first_ = 0, count_ = 0;

    void write_at(const void* data, size_t bytes, off_t offset) {
        if (pwrite(fd_, data, bytes, offset) != static_cast<ssize_t>(bytes))
            throw std::runtime_error("could not write performance history");
    }

    void put(const Sample* samples, size_t n, size_t start) {
        const size_t head = std::min(n, MaxFrames - start);
        write_at(samples, head * sizeof(Sample), 8 + start * sizeof(Sample));
        if (head < n) write_at(samples + head, (n - head) * sizeof(Sample), 8);
    }

  public:
    ~RollingFile() {
        if (fd_ >= 0) close(fd_);
    }

    void append(const std::string& dir, const std::vector<Sample>& frames) {
        static_assert(std::endian::native == std::endian::little && sizeof(Sample) == 32);
        if (fd_ < 0) {
            const auto path = filename(dir, ".ring");
            unsigned files = 0;
            for (const auto& entry : fs::directory_iterator(dir)) {
                if (entry.path().filename().string().starts_with("vkx-") && entry.path().extension() == ".ring" &&
                    ++files >= MaxHistories)
                    throw std::runtime_error("history full; move old .ring recordings out of Performance");
            }
            times_.resize(MaxFrames);
            fd_ = create(path);
            write_at("VKXRING1", 8, 0);
            std::fprintf(stderr, "vkx: saving the last 60 seconds of presents to %s\n", path.c_str());
        }
        // Bound by both time and count. Discard the oldest records when faster
        // than 32768 presents/minute, never the newest ones.
        const auto end = frames.back().elapsed_us;
        size_t expired = 0;
        while (count_ && end - times_[(first_ + expired) % MaxFrames] > 60'000'000) {
            ++expired;
            --count_;
        }
        static constexpr Sample zeros[256]{};
        while (expired) {
            auto n = std::min(expired, std::size(zeros));
            put(zeros, n, first_);
            first_ = (first_ + n) % MaxFrames;
            expired -= n;
        }
        const size_t start = (first_ + count_) % MaxFrames;
        put(frames.data(), frames.size(), start);
        for (size_t i = 0; i < frames.size(); ++i)
            times_[(start + i) % MaxFrames] = frames[i].elapsed_us;
        count_ += frames.size();
        if (count_ > MaxFrames) {
            first_ = (first_ + count_) % MaxFrames;
            count_ = MaxFrames;
        }
    }
};

// Linux process counters, sampled only on the writer. No command lines, paths,
// device names or host identifiers go into the recording.
struct PresentCapture::System {
    uint64_t elapsed_us, cpu_us, peak_rss_kib, major_faults, available_kib;

    static void sample(Clock::time_point start, std::vector<System>& stats) {
        rusage r{};
        if (getrusage(RUSAGE_SELF, &r) != 0) return;
        const auto cpu = [](timeval t) { return uint64_t(t.tv_sec) * 1'000'000 + t.tv_usec; };
        System s{micros(Clock::now() - start), cpu(r.ru_utime) + cpu(r.ru_stime),
                 uint64_t(r.ru_maxrss), uint64_t(r.ru_majflt), 0};
        if (FILE* f = std::fopen("/proc/meminfo", "re")) {
            char line[128];
            while (std::fgets(line, sizeof line, f))
                if (std::sscanf(line, "MemAvailable: %" SCNu64, &s.available_kib) == 1) break;
            std::fclose(f);
        }
        stats.push_back(s);
    }
};

PresentCapture::~PresentCapture() { stop(); }

void PresentCapture::stop() {
    {
        std::lock_guard lk(mutex_);
        quitting_ = true;
        active_.store(false, std::memory_order_relaxed);
        history_.store(false, std::memory_order_relaxed);
    }
    cv_.notify_one();
    if (writer_.joinable()) writer_.join();
}

void PresentCapture::enable_history(const std::string& dir) {
    if (dir.empty()) return;
    try {
        std::lock_guard lk(mutex_);
        if (writer_.joinable()) return;
        quitting_ = false;
        pending_.reserve(PendingFrames);
        origin_ = Clock::now();
        writer_ = std::thread(&PresentCapture::run, this, dir);
        history_.store(true, std::memory_order_relaxed);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "vkx: cannot start performance history: %s\n", e.what());
    }
}

void PresentCapture::toggle(const std::string& dir, std::chrono::milliseconds length) {
    try {
        std::lock_guard lk(mutex_);
        if (manual_) {
            active_.store(false, std::memory_order_relaxed);
        } else {
            if (dir.empty()) return;
            samples_.reserve(MaxFrames);
            quitting_ = false;
            if (!writer_.joinable()) writer_ = std::thread(&PresentCapture::run, this, dir);
            start_ = Clock::now();
            deadline_ = start_ + std::min(length, std::chrono::milliseconds(30s));
            manual_ = true;
            active_.store(true, std::memory_order_relaxed);
            std::fprintf(stderr, "vkx: recording frame times, Shift+F7 to stop\n");
        }
        cv_.notify_one();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "vkx: cannot start performance recording: %s\n", e.what());
    }
}

void PresentCapture::present(uint64_t frame, uint32_t width, uint32_t height, bool generated,
                             uint64_t acquire_ns, uint64_t present_ns) {
    if (!active() && !history_.load(std::memory_order_relaxed)) return;
    std::unique_lock lk(mutex_, std::try_to_lock);
    if (!lk) {
        dropped_.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const auto now = Clock::now();
    const auto dropped = dropped_.load(std::memory_order_relaxed);
    if (history_.load(std::memory_order_relaxed)) {
        if (pending_.size() < PendingFrames)
            pending_.push_back({micros(now - origin_), frame, width, height, generated, dropped + history_overflow_});
        else
            ++history_overflow_;
    }
    if (active()) {
        if (now < deadline_) {
            Sample s{micros(now - start_), frame, width, height, generated, dropped};
            samples_.push_back({s, acquire_ns, present_ns});
        }
        if (now >= deadline_ || samples_.size() == MaxFrames) {
            active_.store(false, std::memory_order_relaxed);
            cv_.notify_one();
        }
    }
}

void PresentCapture::run(std::string dir) try {
    RollingFile rolling;
    std::vector<Sample> batch;
    std::vector<System> stats;
    auto checkpoint = Clock::now() + 1s;
    auto next_stat = Clock::time_point::min();
    for (;;) {
        std::unique_lock lk(mutex_);
        const bool recording = history_.load(std::memory_order_relaxed);
        auto wake = recording ? checkpoint : Clock::time_point::max();
        if (manual_ && active()) wake = std::min({wake, deadline_, next_stat});
        if (!quitting_ && (!manual_ || active()) && Clock::now() < wake) {
            if (wake == Clock::time_point::max()) cv_.wait(lk);
            else cv_.wait_until(lk, wake);
            continue;
        }
        const auto now = Clock::now();
        const bool quit = quitting_;
        const bool finish = manual_ && (!active() || now >= deadline_);
        const bool sample = manual_ && (finish || now >= next_stat);
        const auto start = start_;
        std::vector<Manual> frames;
        if (finish) {
            active_.store(false, std::memory_order_relaxed);
            manual_ = false;
            frames.swap(samples_);
        }
        if (quit || (recording && now >= checkpoint)) {
            checkpoint = now + 1s;
            batch.reserve(PendingFrames);
            batch.swap(pending_);
        }
        lk.unlock();
        if (sample) {
            System::sample(start, stats);
            next_stat = now + 1s;
        }
        if (finish) {
            save(dir, frames, stats);
            stats.clear();
            next_stat = Clock::time_point::min();
        }
        if (!batch.empty()) {
            try {
                rolling.append(dir, batch);
            } catch (const std::exception& e) {
                history_.store(false, std::memory_order_relaxed);
                std::fprintf(stderr, "vkx: performance history stopped: %s\n", e.what());
            }
            batch.clear();
        }
        if (quit) return;
    }
} catch (const std::exception& e) {
    active_.store(false, std::memory_order_relaxed);
    history_.store(false, std::memory_order_relaxed);
    std::fprintf(stderr, "vkx: performance writer stopped: %s\n", e.what());
}

void PresentCapture::save(const std::string& dir, const std::vector<Manual>& frames, const std::vector<System>& stats) try {
    if (frames.empty()) {
        std::fprintf(stderr, "vkx: recording contained no presents\n");
        return;
    }
    const auto path = filename(dir, ".csv");
    const auto temp = path.string() + ".part";
    const int fd = create(temp);
    FILE* file = fdopen(fd, "w");
    if (!file) {
        close(fd);
        throw std::runtime_error("could not open capture stream");
    }
    bool ok = std::fprintf(file, "elapsed_us,frame,width,height,generated,acquire_ns,present_ns,dropped,"
                                 "system_us,cpu_us,peak_rss_kib,major_faults,available_kib\n") > 0;
    size_t i = 0;
    for (const auto& f : frames) {
        const auto& s = f.sample;
        ok &= std::fprintf(file, "%" PRIu64 ",%" PRIu64 ",%u,%u,%u,%" PRIu64 ",%" PRIu64 ",%u,",
                           s.elapsed_us, s.frame, s.width, s.height, s.generated, f.acquire_ns, f.present_ns, s.dropped) > 0;
        // Sparse measurements carry their own timestamp, independent of presentation.
        if (&f == &frames.back() && !stats.empty()) i = stats.size() - 1;
        if (i < stats.size() && (i == 0 || stats[i].elapsed_us <= s.elapsed_us || &f == &frames.back())) {
            const auto& t = stats[i++];
            ok &= std::fprintf(file, "%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "\n",
                               t.elapsed_us, t.cpu_us, t.peak_rss_kib, t.major_faults, t.available_kib) > 0;
        } else {
            ok &= std::fputs(",,,,\n", file) >= 0;
        }
    }
    if (std::fclose(file) != 0 || !ok ||
        renameat2(AT_FDCWD, temp.c_str(), AT_FDCWD, path.c_str(), RENAME_NOREPLACE) != 0)
        throw std::runtime_error("could not save performance capture");
    std::fprintf(stderr, "vkx: saved %zu presents to %s\n", frames.size(), path.c_str());
} catch (const std::exception& e) {
    std::fprintf(stderr, "vkx: performance recording failed: %s\n", e.what());
}
} // namespace host::gfx
