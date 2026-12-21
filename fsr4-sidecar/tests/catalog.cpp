#include "assets/assets.hpp"
#include <fstream>
#include <stdexcept>
using namespace fsr4assets;
namespace fs = std::filesystem;
int main() {
  auto root = fs::current_path() / "catalog-fixture";
  fs::create_directories(root / "int8");
  Scope active(root);
  auto rogue = root / "int8/rogue.spv";
  std::ofstream(rogue) << "loose override";
  if (fsr4assets::exists(rogue))
    throw std::runtime_error("accepted loose file");
  try {
    read(rogue);
    return 1;
  } catch (const std::runtime_error &) {
  }
  auto path = root / "int8/models/4.1.1/weights_standard.bin";
  if (!fsr4assets::exists(path))
    return 2;
  fs::create_directories(path.parent_path());
  std::ofstream(path, std::ios::binary) << std::string(131072, 'x');
  try {
    read(path);
    return 3;
  } catch (const std::runtime_error &e) {
    if (std::string(e.what()).find("SHA256") == std::string::npos)
      throw;
  }
}
