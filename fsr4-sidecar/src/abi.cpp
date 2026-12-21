#include "context-handle.hpp"
#include "rect.hpp"
#include "diagnostics/diagnostics.hpp"
#include <cstdio>
#include <memory>
using namespace fsr4_411;
namespace {
int error(SrMessage *m, const char *why) {
  if (m)
    std::snprintf(m->text, sizeof m->text, "%s", why);
  return -1;
}
// Include time spent in a phase even when the SDK or adapter throws.
class PhaseTimer {
  using Clock = std::chrono::steady_clock;
  SrTimings *times;
  uint64_t SrTimings::*field = &SrTimings::conversion_us;
  Clock::time_point begin;
public:
  explicit PhaseTimer(SrTimings *t) : times(t), begin(t ? Clock::now() : Clock::time_point{}) {}
  void next(uint64_t SrTimings::*next_field) {
    if (!times) return;
    auto now = Clock::now();
    times->*field += std::chrono::duration_cast<std::chrono::microseconds>(now - begin).count();
    begin = now;
    field = next_field;
  }
  ~PhaseTimer() { next(nullptr); }
};
constexpr const char *roles[]{"color", "depth", "motion", "exposure", "reactive", "transparency", "output"};
bool convertible(int i, VkFormat f) {
  switch (i) {
  case 0: case 6:
    return f == VK_FORMAT_R16G16B16A16_SFLOAT || f == VK_FORMAT_R32G32B32A32_SFLOAT ||
           f == VK_FORMAT_B10G11R11_UFLOAT_PACK32 || f == VK_FORMAT_A2B10G10R10_UNORM_PACK32 ||
           f == VK_FORMAT_R8G8B8A8_UNORM || f == VK_FORMAT_B8G8R8A8_UNORM ||
           (i == 0 && f == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32);
  case 1:
    return f == VK_FORMAT_R32_SFLOAT || f == VK_FORMAT_R16_SFLOAT || f == VK_FORMAT_R16_UNORM ||
           f == VK_FORMAT_D32_SFLOAT || f == VK_FORMAT_D16_UNORM ||
           f == VK_FORMAT_D32_SFLOAT_S8_UINT || f == VK_FORMAT_D24_UNORM_S8_UINT;
  case 2: return f == VK_FORMAT_R16G16_SFLOAT || f == VK_FORMAT_R32G32_SFLOAT;
  case 3: return f == VK_FORMAT_R16_SFLOAT || f == VK_FORMAT_R32_SFLOAT || f == VK_FORMAT_R32G32_SFLOAT;
  default: return false;
  }
}
} // namespace
uint32_t larp_fsr4_version() { return FSR4_ABI_VERSION; }
int larp_fsr4_create(const SrDevice *d, const char *root, const SrConfig *cfg,
                     SrContext **out, SrMessage *m) try {
  if (!out)
    return error(m, "missing out pointer");
  *out = nullptr;
  if (!root || !cfg || (cfg->flags & ~63u) ||
      !std::filesystem::path(root).is_absolute())
    return error(m, "unsupported flags or missing absolute assets path");
  fsr4::validateDimensions(cfg->render[0], cfg->render[1], cfg->output[0],
                           cfg->output[1]);
  uint32_t model = larp_fsr4_probe(d, m);
  if (!model)
    return -1;
  auto c = std::make_unique<SrContext>();
  c->adapter = std::make_shared<RectAdapter>(*d);
  c->adapter->init(); // Owned already, so partial initialization can unwind.
  c->model = model;
  c->config = *cfg;
  c->root = root;
  fsr4assets::Scope scope(c->root);
  ContextCreateInfo info{
      .physical_device = d->physical,
      .device = d->device,
      .asset_root = c->root,
      .get_device_proc_addr = d->gdpa,
      .auto_exposure = bool(cfg->flags & 32),
      .depth_inverted = bool(cfg->flags & 8),
      .high_resolution_motion_vectors = bool(cfg->flags & 2),
      .motion_vector_jitter_cancellation = bool(cfg->flags & 4),
      .max_render_width = cfg->render[0],
      .max_render_height = cfg->render[1],
      .max_output_width = cfg->output[0],
      .max_output_height = cfg->output[1],
      .api_version = d->api,
      .robust = bool(d->features->features.robustBufferAccess)};
  c->runtime = model == SR_FP8 ? fsr4fp8::createContext(info)
                               : fsr4int8::createContext(info);
  *out = c.release();
  return 0;
} catch (const std::exception &e) {
  return error(m, e.what());
} catch (...) {
  return error(m, "create failed");
}
int larp_fsr4_configure(SrContext *c, uint32_t mode, SrMessage *m) {
  return c && !c->recorded && mode == 0
             ? 0
             : error(m, "expected linear mode before recording");
}
uint32_t larp_fsr4_query(const SrContext *c) { return c ? c->model : 0; }
VkImage larp_fsr4_query_exposure(const SrContext *c) {
  return c && c->recorded && !c->poisoned && (c->config.flags & 32)
             ? c->runtime->exposureImage() : VK_NULL_HANDLE;
}
void larp_fsr4_destroy(SrContext *c) { delete c; }
int larp_fsr4_dispatch(SrContext *c, VkCommandBuffer cmd, const SrImage *im,
                       const SrFrame *f, SrMessage *m) {
  return larp_fsr4_dispatch_timed(c, cmd, im, f, m, nullptr);
}
int larp_fsr4_dispatch_timed(SrContext *c, VkCommandBuffer cmd, const SrImage *im,
                             const SrFrame *f, SrMessage *m, SrTimings *times) try {
  if (times) *times = {};
  if (!c || !cmd || !im || !f || c->poisoned)
    return error(m, "invalid or poisoned recording context");
  const auto &cfg = c->config;
  if (!std::equal(f->render, f->render + 2, cfg.render) ||
      !std::equal(f->output, f->output + 2, cfg.output) || f->output[0] % 8 ||
      f->output[1] % 8)
    return error(m, "2a requires fixed render size and 8-aligned output");
  if (!std::isfinite(f->pre_exposure) || f->pre_exposure <= 0)
    return error(m, "invalid pre-exposure");
  Image images[7]{};
  Image borrowed[7]{};
  bool display = cfg.flags & 2;
  for (int i = 0; i < 7; i++) {
    const auto &v = im[i];
    if (i == 4 || i == 5) {
      if (v.image) {
        if (m) std::snprintf(m->text, sizeof m->text,
            "slot %d (%s): %s (%d) %ux%u; expected absent mask", i, roles[i],
            fsr4log::vulkanFormat(v.format).c_str(), v.format, v.width, v.height);
        return -1;
      }
      continue;
    }
    if (i == 3 && (cfg.flags & 32))
      continue;
    auto dim = (i == 6 || (i == 2 && display)) ? cfg.output : cfg.render;
    auto format = i == 2               ? VK_FORMAT_R16G16_SFLOAT
                  : (i == 1 || i == 3) ? VK_FORMAT_R32_SFLOAT
                                       : VK_FORMAT_R16G16B16A16_SFLOAT;
    uint32_t w = i == 3 ? 1u : dim[0], h = i == 3 ? 1u : dim[1];
    if (!v.image || !v.view || !convertible(i, v.format) || v.width < w || v.height < h) {
      if (m) std::snprintf(m->text, sizeof m->text,
          "slot %d (%s): %s (%d) %ux%u; expected a non-null %s view convertible to %s covering %ux%u",
          i, roles[i], fsr4log::vulkanFormat(v.format).c_str(), v.format, v.width, v.height,
          i == 6 ? "storage" : "sampled", fsr4log::vulkanFormat(format).c_str(), w, h);
      return -1;
    }
    for (int j = 0; j < i; j++)
      if (v.image == im[j].image)
        return error(m, "overlapping views");
    images[i] = {v.image, VK_NULL_HANDLE, v.view, v.format, v.width, v.height};
    if (v.format != format || v.width != w || v.height != h) {
      borrowed[i] = images[i];
      images[i] = {{}, {}, {}, format, w, h};
    }
  }
  OptimizedConstants k{};
  k.width = f->output[0];
  k.height = f->output[1];
  k.width_lr = f->render[0];
  k.height_lr = f->render[1];
  k.pre_exposure = f->pre_exposure;
  k.reset = f->reset || !c->recorded;
  for (int i = 0; i < 2; i++) {
    if (!std::isfinite(f->vectors[i]) || !std::isfinite(f->jitter[i]))
      return error(m, "invalid motion/jitter");
    float extent = display ? f->output[i] : f->render[i];
    k.inv_size[i] = 1.f / f->output[i];
    k.scale[i] = float(f->output[i]) / f->render[i];
    k.inv_scale[i] = 1.f / k.scale[i];
    k.tex_size[i] = cfg.output[i];
    k.max_render_size[i] = cfg.render[i];
    k.jitter[i] = f->jitter[i];
    k.mv_scale[i] = f->vectors[i] / extent;
    if ((cfg.flags & 4) && !k.reset)
      k.motion_vector_jitter_cancellation[i] =
          (c->previous[i] - f->jitter[i]) / extent;
  }
  fsr4assets::Scope scope(c->root);
  c->poisoned = true;
  PhaseTimer phase(times);
  for (int i = 0; i < 7; ++i) {
    if (!borrowed[i].image) continue;
    auto &dst = images[i];
    dst = c->adapter->target(cmd, i, dst.format, dst.width, dst.height);
    if (i != 6) {
      c->adapter->copy(cmd, f->slot, i, borrowed[i], dst);
      c->adapter->sampled(cmd, dst);
    }
  }
  phase.next(&SrTimings::model_us);
  c->runtime->recordFrame(cmd, f->slot, images[0], images[1], images[2], images[3], {},
                          images[6], k, false, ColorSpace::Linear, times ? &times->new_slot_bytes : nullptr);
  if (borrowed[6].image) {
    phase.next(&SrTimings::conversion_us);
    c->adapter->sampled(cmd, images[6]);
    c->adapter->copy(cmd, f->slot, 6, images[6], borrowed[6]);
  }
  std::copy_n(f->jitter, 2, c->previous);
  c->recorded = true;
  c->poisoned = false;
  return 0;
} catch (const std::exception &e) {
  return error(m, e.what());
} catch (...) {
  return error(m, "dispatch failed");
}
