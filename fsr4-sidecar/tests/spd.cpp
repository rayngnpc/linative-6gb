#include "runtime/spd-patch.hpp"
#include <fstream>
int main(int argc, char** argv) {
    if (argc != 3) return 1;
    std::ifstream in(argv[1], std::ios::binary | std::ios::ate);
    auto n = in.tellg();
    if (n <= 0 || n % 4) return 2;
    std::vector<uint32_t> words(n / 4);
    if (!in.seekg(0).read(reinterpret_cast<char*>(words.data()), n)) return 3;
    auto patched = fsr4runtime::patchSpd(words);
    return !std::ofstream(argv[2], std::ios::binary).write(
        reinterpret_cast<const char*>(patched.data()), patched.size() * 4);
}
