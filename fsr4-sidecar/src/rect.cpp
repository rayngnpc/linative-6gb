#include "rect.hpp"
#include "diagnostics/diagnostics.hpp"
#include "rect-spv.h"
namespace fsr4_411 {
constexpr auto compute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
constexpr auto read = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
constexpr auto write = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
RectAdapter::RectAdapter(const SrDevice &d)
    : device(d.device), physical(d.physical),
      barrier(fsr4vk::loadPromotedDeviceFunction<PFN_vkCmdPipelineBarrier2>(
          device, d.gdpa, d.api, "vkCmdPipelineBarrier2",
          "vkCmdPipelineBarrier2KHR")) {}
RectAdapter::~RectAdapter() {
  for (auto [_, pool] : pools)
    vkDestroyDescriptorPool(device, pool, nullptr);
  for (auto &im : scratch)
    destroyImage(device, im);
  vkDestroyPipeline(device, pipeline, nullptr);
  vkDestroyShaderModule(device, module, nullptr);
  vkDestroyPipelineLayout(device, layout, nullptr);
  vkDestroyDescriptorSetLayout(device, sets, nullptr);
}
void RectAdapter::init() {
  const auto start = fsr4log::Clock::now();
  VkDescriptorSetLayoutBinding b[]{
      {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT}};
  VkDescriptorSetLayoutCreateInfo sc{
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  sc.bindingCount = 2;
  sc.pBindings = b;
  check(vkCreateDescriptorSetLayout(device, &sc, nullptr, &sets),
        "rect set layout");
  VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
  VkPipelineLayoutCreateInfo lc{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  lc.setLayoutCount = 1;
  lc.pSetLayouts = &sets;
  lc.pushConstantRangeCount = 1;
  lc.pPushConstantRanges = &pc;
  check(vkCreatePipelineLayout(device, &lc, nullptr, &layout), "rect layout");
  VkShaderModuleCreateInfo mc{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  mc.codeSize = sizeof(rect_spv);
  mc.pCode = rect_spv;
  check(vkCreateShaderModule(device, &mc, nullptr, &module), "rect shader");
  VkComputePipelineCreateInfo ci{
      VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  ci.layout = layout;
  ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  ci.stage.module = module;
  ci.stage.pName = "main";
  check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr,
                                 &pipeline),
        "rect pipeline");
  fsr4log::pipelineCreated("rect-conversion", start);
}
Image RectAdapter::target(VkCommandBuffer cmd, int role, VkFormat format,
                          uint32_t w, uint32_t h) {
  checkDestination(format);
  auto &im = scratch[role];
  if (!im.image)
    im = createImage(physical, device, w, h, format,
                     VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT);
  // Fixed context dimensions. Discard old contents even on list replay, but
  // wait for any previous model read or conversion write before overwriting.
  imageBarrier(barrier, cmd, im.image, VK_IMAGE_LAYOUT_UNDEFINED,
               VK_IMAGE_LAYOUT_GENERAL, compute, read | write, compute, write);
  return im;
}
void RectAdapter::sampled(VkCommandBuffer cmd, const Image &im) {
  imageBarrier(barrier, cmd, im.image, VK_IMAGE_LAYOUT_GENERAL,
               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, compute, write,
               compute, read);
}
void RectAdapter::checkDestination(VkFormat format) {
  if (!writable.contains(format)) {
    VkFormatProperties3 props{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
    VkFormatProperties2 p{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, &props};
    vkGetPhysicalDeviceFormatProperties2(physical, format, &p);
    constexpr auto needed =
        VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT |
        VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
    if ((props.optimalTilingFeatures & needed) != needed)
      throw std::runtime_error(
          "rect destination lacks formatless storage write");
    writable.insert(format);
  }
}
void RectAdapter::copy(VkCommandBuffer cmd, uint32_t slot, int role,
                       const Image &src, const Image &dst) {
  checkDestination(dst.format);
  auto &pool = pools[slot];
  if (!pool) {
    VkDescriptorPoolSize sizes[]{{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 5},
                                 {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 5}};
    VkDescriptorPoolCreateInfo pc{
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pc.maxSets = 5;
    pc.poolSizeCount = 2;
    pc.pPoolSizes = sizes;
    check(vkCreateDescriptorPool(device, &pc, nullptr, &pool), "rect pool");
  }
  auto &set = bindings[{slot, role}];
  if (!set) {
    VkDescriptorSetAllocateInfo a{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    a.descriptorPool = pool;
    a.descriptorSetCount = 1;
    a.pSetLayouts = &sets;
    check(vkAllocateDescriptorSets(device, &a, &set), "rect set");
  }
  VkDescriptorImageInfo images[]{
      {{}, src.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      {{}, dst.view, VK_IMAGE_LAYOUT_GENERAL}};
  VkWriteDescriptorSet updates[2]{};
  for (uint32_t i = 0; i < 2; ++i) {
    updates[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    updates[i].dstSet = set;
    updates[i].dstBinding = i;
    updates[i].descriptorCount = 1;
    updates[i].descriptorType =
        i ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    updates[i].pImageInfo = &images[i];
  }
  vkUpdateDescriptorSets(device, 2, updates, 0, nullptr);
  uint32_t size[]{std::min(src.width, dst.width),
                  std::min(src.height, dst.height)};
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1,
                          &set, 0, nullptr);
  vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(size),
                     size);
  vkCmdDispatch(cmd, (size[0] + 7) / 8, (size[1] + 7) / 8, 1);
}
} // namespace fsr4_411
