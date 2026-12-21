#include "context-handle.hpp"
#include <stdexcept>
#include <unordered_map>
using namespace fsr4_411;
namespace {
struct Recorder final : QualityContext {
  OptimizedConstants last{};
  std::unordered_map<uint32_t, OptimizedConstants> storage;
  int count = 0;
  bool fail = false;
  VkImage exposureImage() const override { return (VkImage)(uintptr_t)42; }
  void recordFrame(VkCommandBuffer, uint32_t slot, Image color, Image, Image, Image exposure,
                   Image mask, Image output, OptimizedConstants k, bool staging,
                   ColorSpace, uint64_t* bytes) override {
    if (bytes && !storage.contains(slot)) *bytes = 1024;
    if (staging || mask.image || exposure.image || color.width != 128 ||
        output.width != 256)
      throw std::runtime_error("invalid frame contract");
    ++count;
    storage[slot] = last = k;
    if (fail)
      throw std::runtime_error("pipeline failure");
  }
};
void require(bool v) {
  if (!v)
    throw std::runtime_error("frame ABI assertion failed");
}
} // namespace
int main() {
  for (auto family : {fsr4runtime::PostpassFamily::Shared, fsr4runtime::PostpassFamily::Standard,
                      fsr4runtime::PostpassFamily::UltraPerformance}) {
    for (bool automatic : {false, true}) {
      auto endpoint = fsr4runtime::selectColorEndpointShaders(
          "/model", ColorSpace::Linear, {.auto_exposure = automatic}, family);
      require(endpoint.postpass.filename() == (automatic ? "auto.spv" : "external.spv"));
      require(endpoint.updates_exposure == !automatic);
    }
  }
  auto ctx = std::make_unique<SrContext>();
  auto r = std::make_unique<Recorder>();
  auto &recorder = *r;
  ctx->runtime = std::move(r);
  ctx->config = {32 | 4, {128, 128}, {256, 256}};
  SrImage im[7]{};
  for (int i : {0, 1, 2, 6})
    im[i] = {(VkImage)(uintptr_t)(i + 1), (VkImageView)(uintptr_t)(i + 1),
             i == 1   ? VK_FORMAT_R32_SFLOAT
             : i == 2 ? VK_FORMAT_R16G16_SFLOAT
                      : VK_FORMAT_R16G16B16A16_SFLOAT,
             i == 6 ? 256u : 128u, i == 6 ? 256u : 128u};
  SrFrame f{{128, 128}, {256, 256}, {.25f, 0}, {1, 1}, 1.f, 0};
  SrMessage m{};
  SrTimings times{99, 99};
  require(larp_fsr4_dispatch_timed(nullptr, {}, im, &f, &m, &times) != 0 &&
          times.conversion_us == 0 && times.model_us == 0);
  auto run = [&] {
    return larp_fsr4_dispatch(ctx.get(), (VkCommandBuffer)1, im, &f, &m);
  };
  require(larp_fsr4_configure(ctx.get(), 1, &m) != 0 &&
          larp_fsr4_configure(ctx.get(), 0, &m) == 0);
  im[6].format = VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
  require(run() != 0 && std::string(m.text).find("slot 6 (output)") != std::string::npos);
  im[6].format = VK_FORMAT_R16G16B16A16_SFLOAT;
  im[1].height = 127;
  require(run() != 0 && std::string(m.text).find("128x127") != std::string::npos &&
          std::string(m.text).find("covering 128x128") != std::string::npos);
  im[1].height = 128;
  im[4] = im[0];
  require(run() != 0 && std::string(m.text).find("slot 4 (reactive)") != std::string::npos);
  im[4] = {};
  auto saved = im[6];
  im[6].image = im[0].image;
  require(run() != 0);
  im[6] = saved;
  ctx->config.flags = 0;
  require(run() != 0);
  ctx->config.flags = 32 | 4;
  require(!recorder.count && !larp_fsr4_query_exposure(ctx.get()));
  auto timed = [&] { return larp_fsr4_dispatch_timed(ctx.get(), (VkCommandBuffer)1, im, &f, &m, &times); };
  require(timed() == 0 && times.new_slot_bytes == 1024 && recorder.last.reset &&
          recorder.last.mv_scale[0] == 1.f / 128);
  require(larp_fsr4_query_exposure(ctx.get()) == recorder.exposureImage());
  f.jitter[0] = -.25f;
  require(timed() == 0 && times.new_slot_bytes == 0 && !recorder.last.reset &&
          recorder.last.motion_vector_jitter_cancellation[0] == .5f / 128);
  require(larp_fsr4_configure(ctx.get(), 0, &m) != 0);
  for (uint32_t slot = 1; slot <= 80; ++slot) {
    f.slot = slot;
    f.jitter[0] = float(slot);
    require(run() == 0);
  }
  require(recorder.storage.size() == 81 && recorder.storage[0].jitter[0] == -.25f);
  f.slot = 3; // retired slot reused without disturbing a retained neighbor
  require(run() == 0 && recorder.storage[2].jitter[0] == 2.f);
  recorder.fail = true;
  require(run() != 0);
  recorder.fail = false;
  require(run() != 0 && recorder.count == 84);
}
