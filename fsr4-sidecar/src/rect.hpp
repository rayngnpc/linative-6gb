#pragma once
#include "larp_fsr4.h"
#include "runtime/resources.hpp"
#include <map>
#include <set>

namespace fsr4_411 {
// Same serialization and lifetime as model history. Images are reused on the
// queue; descriptor sets, which are consumed at execution, follow slot leases.
class RectAdapter {
  VkDevice device;
  VkPhysicalDevice physical;
  PFN_vkCmdPipelineBarrier2 barrier;
  VkDescriptorSetLayout sets{};
  VkPipelineLayout layout{};
  VkPipeline pipeline{};
  VkShaderModule module{};
  std::map<uint32_t, VkDescriptorPool> pools;
  std::map<std::pair<uint32_t, int>, VkDescriptorSet> bindings;
  std::set<VkFormat> writable;
  Image scratch[7]{};
  void checkDestination(VkFormat);

public:
  explicit RectAdapter(const SrDevice &);
  ~RectAdapter();
  void init();
  Image target(VkCommandBuffer, int role, VkFormat, uint32_t w, uint32_t h);
  void copy(VkCommandBuffer, uint32_t slot, int role, const Image &src,
            const Image &dst);
  void sampled(VkCommandBuffer, const Image &);
};
} // namespace fsr4_411
