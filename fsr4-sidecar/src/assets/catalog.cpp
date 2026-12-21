#include "assets/assets.hpp"
#include <algorithm>
#include <fstream>
#include <stdexcept>
namespace fsr4assets {
namespace {
struct Payload {
  const char *file;
  size_t size, stored;
  int base;
  const char *sha, *stored_sha;
};
struct Alias {
  std::string_view key;
  int id;
};
#include "catalog.inc"
thread_local const std::filesystem::path *root;
auto lookup(const std::filesystem::path &path) {
  if (!root)
    throw std::logic_error("no asset scope");
  auto key = path.lexically_relative(*root).generic_string();
  return std::pair{key,
                   std::lower_bound(std::begin(aliases), std::end(aliases), key,
                                    [](const Alias &a, const auto &k) {
                                      return a.key < k;
                                    })};
}
std::vector<uint8_t> load(int id) {
  const auto &p = payloads[id];
  std::ifstream in(*root / p.file, std::ios::binary | std::ios::ate);
  if (!in || in.tellg() != std::streamoff(p.stored))
    throw std::runtime_error(std::string("missing/wrong-sized asset: ") +
                             p.file);
  std::vector<uint8_t> b(p.stored);
  if (!in.seekg(0).read(reinterpret_cast<char *>(b.data()), b.size()))
    throw std::runtime_error("asset read failed");
  verifySha256(b, p.stored_sha);
  if (p.base >= 0) {
    b = applyDelta(load(p.base), b);
    verifySha256(b, p.sha);
  }
  if (b.size() != p.size)
    throw std::runtime_error("wrong decoded size");
  return b;
}
} // namespace
Scope::Scope(const std::filesystem::path &p) : previous(root) { root = &p; }
Scope::~Scope() { root = previous; }
bool exists(const std::filesystem::path &p) {
  auto [k, a] = lookup(p);
  return a != std::end(aliases) && (a->key == k || a->key.starts_with(k + "/"));
}
std::vector<uint8_t> read(const std::filesystem::path &p) {
  auto [k, a] = lookup(p);
  if (a == std::end(aliases) || a->key != k)
    throw std::runtime_error("unknown catalog asset: " + k);
  return load(a->id);
}
} // namespace fsr4assets
