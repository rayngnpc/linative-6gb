// vkx_mv_reproject: checks the motion vectors of an F7 pair (two consecutive DLSS evaluations' inputs, written by
// the F7 capture as dlss-f<frame>-{mv,color}.{bin,txt}). See host/gfx/mv_reproject.h for what is measured.
//
//   vkx_mv_reproject <capture folder> [--pair N] [--out DIR] [--moving-px F]
//       the latest complete pair in the folder (or pair N)
//   vkx_mv_reproject <first prefix> <second prefix> [--out DIR] [--moving-px F]
//       explicit prefixes, e.g. .../dlss-f5439- .../dlss-f5440-
//
// Prints the report and writes dlss-pair<first>-<second>-{error.png,better.png,report.txt} into --out (default: the
// folder of the second prefix).
#include "gfx/dlss_input_dump.h"
#include "gfx/mv_reproject.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace mr = host::gfx::mv_reproject;
namespace dd = host::gfx::dlss_dump;

namespace {

bool read_file(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f)
        return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

bool write_file(const std::string& path, const std::vector<uint8_t>& data) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
    return bool(f);
}

float to_f(const std::string& s) { return s.empty() ? 0.0f : std::strtof(s.c_str(), nullptr); }
unsigned long long to_u(const std::string& s) { return s.empty() ? 0ull : std::strtoull(s.c_str(), nullptr, 10); }

void pair_of(const std::string& s, float& a, float& b) {
    a = b = 0.0f;
    const size_t c = s.find(',');
    if (c == std::string::npos)
        return;
    a = to_f(s.substr(0, c));
    b = to_f(s.substr(c + 1));
}

bool load(const std::string& prefix, mr::Frame& f, std::string& why) {
    std::string mv_txt, mv_bin, c_txt, c_bin;
    if (!read_file(prefix + "mv.txt", mv_txt) || !read_file(prefix + "mv.bin", mv_bin)) {
        why = "cannot read " + prefix + "mv.txt/.bin";
        return false;
    }
    if (!read_file(prefix + "color.txt", c_txt) || !read_file(prefix + "color.bin", c_bin)) {
        why = "cannot read " + prefix + "color.txt/.bin";
        return false;
    }
    const auto mv_fmt = VkFormat(std::atoi(mr::kv(mv_txt, "format").c_str()));
    f.mv_width = uint32_t(to_u(mr::kv(mv_txt, "width")));
    f.mv_height = uint32_t(to_u(mr::kv(mv_txt, "height")));
    if (!dd::decode_mv(mv_fmt, f.mv_width, f.mv_height, mv_bin.data(), mv_bin.size(), f.mv)) {
        why = prefix + "mv.bin: format " + std::to_string(int(mv_fmt)) + " not read or too short";
        return false;
    }
    const auto c_fmt = VkFormat(std::atoi(mr::kv(c_txt, "format").c_str()));
    f.width = uint32_t(to_u(mr::kv(c_txt, "width")));
    f.height = uint32_t(to_u(mr::kv(c_txt, "height")));
    if (!dd::decode_color(c_fmt, f.width, f.height, c_bin.data(), c_bin.size(), f.rgb, f.hdr)) {
        why = prefix + "color.bin: format " + std::to_string(int(c_fmt)) + " not read or too short";
        return false;
    }
    pair_of(mr::kv(mv_txt, "mv_scale", "1,1"), f.mv_scale_x, f.mv_scale_y);
    pair_of(mr::kv(mv_txt, "jitter", "0,0"), f.jitter_x, f.jitter_y);
    f.mv_jittered = mr::kv(mv_txt, "mv_jittered") == "1";
    f.frame = to_u(mr::kv(mv_txt, "frame"));
    return true;
}

int usage() {
    std::fprintf(stderr,
                 "usage: vkx_mv_reproject <capture folder> [--pair N] [--out DIR] [--moving-px F]\n"
                 "       vkx_mv_reproject <first prefix> <second prefix> [--out DIR] [--moving-px F]\n");
    return 2;
}

} // namespace

int main(int argc, char** argv) {
    std::vector<std::string> pos;
    std::string out_dir;
    long long want_pair = -1;
    float moving_px = 0.1f;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--out" && i + 1 < argc)
            out_dir = argv[++i];
        else if (a == "--pair" && i + 1 < argc)
            want_pair = std::atoll(argv[++i]);
        else if (a == "--moving-px" && i + 1 < argc)
            moving_px = std::strtof(argv[++i], nullptr);
        else if (a.rfind("--", 0) == 0)
            return usage();
        else
            pos.push_back(a);
    }
    std::string first, second;
    if (pos.size() == 2) {
        first = pos[0], second = pos[1];
    } else if (pos.size() == 1 && fs::is_directory(pos[0])) {
        // pair id -> (index -> prefix)
        std::map<unsigned long long, std::map<unsigned, std::string>> pairs;
        for (const auto& e : fs::directory_iterator(pos[0])) {
            const std::string name = e.path().filename().string();
            if (name.rfind("dlss-f", 0) != 0 || name.size() < 7 || name.compare(name.size() - 7, 7, "-mv.txt") != 0)
                continue;
            std::string txt;
            if (!read_file(e.path().string(), txt))
                continue;
            const std::string id = mr::kv(txt, "pair");
            if (id.empty() || id == "0")
                continue; // a single-frame capture from before pairs
            const std::string prefix = e.path().string().substr(0, e.path().string().size() - 6); // keep "-"
            pairs[to_u(id)][unsigned(to_u(mr::kv(txt, "pair_index")))] = prefix;
        }
        for (auto it = pairs.rbegin(); it != pairs.rend(); ++it) {
            if ((want_pair < 0 || (unsigned long long)want_pair == it->first) && it->second.count(0) &&
                it->second.count(1)) {
                first = it->second[0], second = it->second[1];
                break;
            }
        }
        if (first.empty()) {
            std::fprintf(stderr, "no complete pair%s in %s\n", want_pair >= 0 ? " with that id" : "",
                         pos[0].c_str());
            return 1;
        }
    } else {
        return usage();
    }
    mr::Frame prev, cur;
    std::string why;
    if (!load(first, prev, why) || !load(second, cur, why)) {
        std::fprintf(stderr, "%s\n", why.c_str());
        return 1;
    }
    const mr::Result r = mr::reproject(prev, cur, moving_px);
    const std::string text = mr::report(r, prev, cur);
    std::fputs(("first=" + first + "\nsecond=" + second + "\n" + text).c_str(), stdout);
    if (!r.ok)
        return 1;
    if (out_dir.empty())
        out_dir = fs::path(second).parent_path().string();
    const std::string stem = out_dir + "/dlss-pair" + std::to_string(prev.frame) + "-" + std::to_string(cur.frame);
    const std::vector<uint8_t> e = dd::encode_png_rgba(r.width, r.height, r.error_rgba.data());
    const std::vector<uint8_t> b = dd::encode_png_rgba(r.width, r.height, r.better_rgba.data());
    const std::vector<uint8_t> t(text.begin(), text.end());
    const bool ok = write_file(stem + "-error.png", e) && write_file(stem + "-better.png", b) &&
                    write_file(stem + "-report.txt", t);
    std::printf("wrote %s-{error.png,better.png,report.txt}%s\n", stem.c_str(), ok ? "" : " (FAILED)");
    return ok ? 0 : 1;
}
