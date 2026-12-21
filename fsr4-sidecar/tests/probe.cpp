#include "larp_fsr4.h"
#include <cstring>
#include <stdexcept>
namespace {
void require(bool ok) {
  if (!ok)
    throw std::runtime_error("unexpected model decision");
}
void VKAPI_CALL properties(VkPhysicalDevice, VkPhysicalDeviceProperties2 *p) {
  auto &l = p->properties.limits;
  l.maxComputeWorkGroupInvocations = l.maxComputeWorkGroupSize[0] = 256;
  l.maxBoundDescriptorSets = 6;
  l.maxPerStageResources = 640;
  l.maxDescriptorSetStorageBuffers = l.maxPerStageDescriptorStorageBuffers =
      256;
  l.maxDescriptorSetSamplers = l.maxPerStageDescriptorSamplers =
      l.maxDescriptorSetSampledImages = l.maxPerStageDescriptorSampledImages =
          l.maxDescriptorSetUniformBuffers =
              l.maxPerStageDescriptorUniformBuffers =
                  l.maxDescriptorSetStorageImages =
                      l.maxPerStageDescriptorStorageImages = 128;
  for (auto n = static_cast<VkBaseOutStructure *>(p->pNext); n; n = n->pNext)
    switch (n->sType) {
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES: {
      auto a = (VkPhysicalDeviceVulkan11Properties *)n;
      a->subgroupSupportedOperations = VK_SUBGROUP_FEATURE_QUAD_BIT;
      a->subgroupSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT;
      break;
    }
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES: {
      auto a = (VkPhysicalDeviceVulkan12Properties *)n;
      a->shaderDenormPreserveFloat16 = 1;
      a->driverID = VK_DRIVER_ID_MESA_RADV;
      break;
    }
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES: {
      auto a = (VkPhysicalDeviceVulkan13Properties *)n;
      a->maxComputeWorkgroupSubgroups = 8;
      a->minSubgroupSize = a->maxSubgroupSize = 32;
      a->requiredSubgroupSizeStages = VK_SHADER_STAGE_COMPUTE_BIT;
      break;
    }
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR:
      ((VkPhysicalDeviceCooperativeMatrixPropertiesKHR *)n)
          ->cooperativeMatrixSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT;
      break;
    default:
      break;
    }
}
void VKAPI_CALL formats(VkPhysicalDevice, VkFormat, VkFormatProperties2 *f) {
  ((VkFormatProperties3 *)f->pNext)->optimalTilingFeatures = ~0ull;
}
bool e4Accumulator = false;
VkResult VKAPI_CALL matrices(VkPhysicalDevice, uint32_t *count,
                             VkCooperativeMatrixPropertiesKHR *r) {
  *count = e4Accumulator ? 3 : 2;
  if (r)
    for (uint32_t i = 0; i < *count; i++) {
      r[i].MSize = r[i].NSize = r[i].KSize = 16;
      r[i].scope = VK_SCOPE_SUBGROUP_KHR;
      r[i].AType = r[i].BType =
          i ? VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT : VK_COMPONENT_TYPE_FLOAT16_KHR;
      r[i].CType = r[i].ResultType = i == 2 ? VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT
                                            : VK_COMPONENT_TYPE_FLOAT32_KHR;
    }
  return VK_SUCCESS;
}
PFN_vkVoidFunction VKAPI_CALL resolve(VkInstance, const char *name) {
  if (!strcmp(name, "vkGetPhysicalDeviceProperties2"))
    return (PFN_vkVoidFunction)properties;
  if (!strcmp(name, "vkGetPhysicalDeviceFormatProperties2"))
    return (PFN_vkVoidFunction)formats;
  if (!strcmp(name, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"))
    return (PFN_vkVoidFunction)matrices;
  return nullptr;
}
} // namespace
int main() {
  VkPhysicalDeviceCooperativeMatrixMaintenance1FeaturesEXT ext{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_MAINTENANCE_1_FEATURES_EXT};
  ext.cooperativeMatrixConversions = 1;
  VkPhysicalDeviceCooperativeMatrix2FeaturesNV nv{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV, &ext};
  VkPhysicalDeviceShaderFloat8FeaturesEXT f{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT, &nv, 1, 1};
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR mx{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, &f, 1};
  VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR deriv{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR,
      &mx};
  deriv.computeDerivativeGroupLinear = 1;
  VkPhysicalDeviceVulkan12Features a{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &deriv};
  a.bufferDeviceAddress = a.runtimeDescriptorArray = a.shaderInt8 =
      a.shaderFloat16 = a.vulkanMemoryModel = a.storageBuffer8BitAccess = 1;
  VkPhysicalDeviceVulkan13Features b{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &a};
  b.synchronization2 = b.subgroupSizeControl = b.computeFullSubgroups =
      b.shaderIntegerDotProduct = 1;
  VkPhysicalDeviceDescriptorBufferFeaturesEXT buf{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT, &b, 1};
  VkPhysicalDeviceFeatures2 head{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                                 &buf};
  head.features.shaderInt16 =
      head.features.shaderStorageImageWriteWithoutFormat =
          head.features.shaderStorageImageExtendedFormats =
              head.features.shaderStorageImageReadWithoutFormat = 1;
  const char *names[] = {"VK_EXT_descriptor_buffer",
                         "VK_KHR_compute_shader_derivatives",
                         "VK_KHR_cooperative_matrix",
                         "VK_EXT_shader_float8",
                         "VK_EXT_cooperative_matrix_maintenance1",
                         "VK_NV_cooperative_matrix2"};
  SrDevice d{
      (VkInstance)1,
      (VkPhysicalDevice)2,
      (VkDevice)3,
      resolve,
      [](VkDevice, const char *) -> PFN_vkVoidFunction { return nullptr; },
      &head,
      names,
      5,
      VK_API_VERSION_1_3};
  SrMessage m{};
  require(larp_fsr4_probe(&d, &m) ==
          SR_INT8); // EXT alone does not legalize NV.
  nv.cooperativeMatrixConversions = 1;
  require(larp_fsr4_probe(&d, &m) == SR_INT8); // feature but no extension
  ++d.count;
  // RX 9070 XT exposes E4M3 operands, not an E4M3 accumulator.
  require(larp_fsr4_probe(&d, &m) == SR_INT8);
  require(std::strstr(m.text, "E4M3 accumulator"));
  deriv.computeDerivativeGroupLinear = 0;
  require(larp_fsr4_probe(&d, &m) == SR_NONE);
  deriv.computeDerivativeGroupLinear = 1;
  e4Accumulator = true;
  require(larp_fsr4_probe(&d, &m) == SR_FP8);
  nv.cooperativeMatrixConversions = 0;
  require(larp_fsr4_probe(&d, &m) == SR_INT8);
  deriv.computeDerivativeGroupLinear = 0;
  require(larp_fsr4_probe(&d, &m) == SR_NONE);
  deriv.computeDerivativeGroupLinear = 1;
  buf.descriptorBuffer = 0;
  require(larp_fsr4_probe(&d, &m) == SR_NONE);
}
