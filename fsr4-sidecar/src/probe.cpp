#include "larp_fsr4.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>
namespace {
template <class T> const T *node(const SrDevice &d, VkStructureType type) {
  for (auto p = static_cast<const VkBaseInStructure *>(d.features->pNext); p;
       p = p->pNext)
    if (p->sType == type)
      return reinterpret_cast<const T *>(p);
  return nullptr;
}
} // namespace
uint32_t larp_fsr4_probe(const SrDevice *ptr, SrMessage *m) try {
  auto no = [&](const char *reason) {
    if (m)
      std::snprintf(m->text, sizeof m->text, "%s", reason);
    return SR_NONE;
  };
  if (!ptr || !ptr->device || !ptr->instance || !ptr->physical || !ptr->gdpa ||
      !ptr->gipa || !ptr->features ||
      ptr->features->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 ||
      !ptr->extensions || ptr->api < VK_API_VERSION_1_3)
    return no("missing created-device chain/handles or Vulkan 1.3");
  const auto &d = *ptr;
  auto ext = [&](const char *n) {
    for (unsigned i = 0; i < d.count; i++)
      if (d.extensions[i] && !strcmp(d.extensions[i], n))
        return true;
    return false;
  };
#define NODE(T, ST)                                                            \
  node<VkPhysicalDevice##T>(d, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_##ST)
  const auto a = NODE(Vulkan12Features, VULKAN_1_2_FEATURES);
  const auto b = NODE(Vulkan13Features, VULKAN_1_3_FEATURES);
  const auto db =
      NODE(DescriptorBufferFeaturesEXT, DESCRIPTOR_BUFFER_FEATURES_EXT);
  if (!ext("VK_EXT_descriptor_buffer") || !db || !db->descriptorBuffer)
    return no("descriptor buffers not enabled");
  if (!a || !a->bufferDeviceAddress || !a->runtimeDescriptorArray ||
      !a->shaderInt8 || !a->shaderFloat16)
    return no(
        "missing enabled BDA/runtimeDescriptorArray/shaderInt8/shaderFloat16");
  if (!b || !b->synchronization2 || !b->subgroupSizeControl ||
      !b->computeFullSubgroups)
    return no("missing enabled synchronization2/subgroup size control/full "
              "subgroups");
  const auto &core = d.features->features;
  if (!core.shaderInt16 || !core.shaderStorageImageWriteWithoutFormat ||
      !core.shaderStorageImageExtendedFormats)
    return no("missing enabled shaderInt16 or storage image features");
  VkPhysicalDeviceVulkan11Properties p11{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES};
  VkPhysicalDeviceVulkan12Properties p12{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES, &p11};
  VkPhysicalDeviceVulkan13Properties p13{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES, &p12};
  VkPhysicalDeviceDescriptorBufferPropertiesEXT props{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT, &p13};
  auto properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
      d.gipa(d.instance, "vkGetPhysicalDeviceProperties2"));
  auto formats = reinterpret_cast<PFN_vkGetPhysicalDeviceFormatProperties2>(
      d.gipa(d.instance, "vkGetPhysicalDeviceFormatProperties2"));
  if (!properties || !formats)
    return no("missing physical-device queries");
  VkPhysicalDeviceCooperativeMatrixPropertiesKHR matrix{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR};
  if (ext("VK_KHR_cooperative_matrix"))
    p11.pNext = &matrix;
  VkPhysicalDeviceProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                                &props};
  properties(d.physical, &p);
  auto &l = p.properties.limits;
  if (l.maxComputeWorkGroupInvocations < 256 ||
      l.maxComputeWorkGroupSize[0] < 256 ||
      p13.maxComputeWorkgroupSubgroups < 8)
    return no("missing compute workgroup capacity");
  if (l.maxBoundDescriptorSets < 6 || l.maxPerStageResources < 640 ||
      std::min(l.maxDescriptorSetStorageBuffers,
               l.maxPerStageDescriptorStorageBuffers) < 256 ||
      std::min({l.maxDescriptorSetSamplers, l.maxPerStageDescriptorSamplers,
                l.maxDescriptorSetSampledImages,
                l.maxPerStageDescriptorSampledImages,
                l.maxDescriptorSetUniformBuffers,
                l.maxPerStageDescriptorUniformBuffers,
                l.maxDescriptorSetStorageImages,
                l.maxPerStageDescriptorStorageImages}) < 128)
    return no("descriptor set layout exceeds device limits");
  if (!p12.shaderDenormPreserveFloat16 ||
      !(p11.subgroupSupportedOperations & VK_SUBGROUP_FEATURE_QUAD_BIT) ||
      !(p11.subgroupSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
      p13.minSubgroupSize > 32 || p13.maxSubgroupSize < 32 ||
      !(p13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT))
    return no("missing compute quad, wave32 or FP16 denorm preserve");
  for (auto fmt : {VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32_SFLOAT,
                   VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R32_UINT,
                   VK_FORMAT_R8_UNORM, VK_FORMAT_R16G16_SFLOAT}) {
    VkFormatProperties3 f{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
    VkFormatProperties2 fp{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, &f};
    formats(d.physical, fmt, &fp);
    if (fmt == VK_FORMAT_R16G16B16A16_SFLOAT &&
        !(f.optimalTilingFeatures &
          VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT))
      return no("RGBA16F formatless store unsupported");
    if (!(f.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) ||
        (fmt != VK_FORMAT_R16G16_SFLOAT &&
         !(f.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)))
      return no("missing sampled/storage image format");
  }
  const auto nv =
      NODE(CooperativeMatrix2FeaturesNV, COOPERATIVE_MATRIX_2_FEATURES_NV);
  const auto mx =
      NODE(CooperativeMatrixFeaturesKHR, COOPERATIVE_MATRIX_FEATURES_KHR);
  const auto f8 = NODE(ShaderFloat8FeaturesEXT, SHADER_FLOAT8_FEATURES_EXT);
  const auto maintenance = NODE(CooperativeMatrixMaintenance1FeaturesEXT,
                                COOPERATIVE_MATRIX_MAINTENANCE_1_FEATURES_EXT);
  const char *why = "VK_NV_cooperative_matrix2/cooperativeMatrixConversions "
                    "not enabled (NV capability 5431 != EXT 5429)";
  if (ext("VK_NV_cooperative_matrix2") && nv &&
      nv->cooperativeMatrixConversions) {
    why = "missing FP8 feature, matrix shape, or qualified RADV layout";
    if ((matrix.cooperativeMatrixSupportedStages &
         VK_SHADER_STAGE_COMPUTE_BIT) &&
        p12.driverID == VK_DRIVER_ID_MESA_RADV && ext("VK_EXT_shader_float8") &&
        ext("VK_KHR_cooperative_matrix") && mx && mx->cooperativeMatrix && f8 &&
        f8->shaderFloat8 && f8->shaderFloat8CooperativeMatrix &&
        a->storageBuffer8BitAccess && a->vulkanMemoryModel &&
        core.shaderStorageImageReadWithoutFormat) {
      auto fn = reinterpret_cast<
          PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(d.gipa(
          d.instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
      uint32_t n = 0;
      if (fn && fn(d.physical, &n, nullptr) == VK_SUCCESS && n) {
        std::vector<VkCooperativeMatrixPropertiesKHR> rows(
            n, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
        bool half = false, e4 = false, e4Accumulator = false;
        if (fn(d.physical, &n, rows.data()) == VK_SUCCESS) {
          for (uint32_t i = 0; i < n; ++i) {
            const auto &r = rows[i];
            if (r.MSize != 16 || r.NSize != 16 ||
                r.scope != VK_SCOPE_SUBGROUP_KHR)
              continue;
            // The pinned shaders also declare an E4M3 MatrixAccumulator
            // for intermediate conversions, independently of the multiply.
            e4Accumulator |= r.CType == VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT;
            if (r.KSize == 16 && !r.saturatingAccumulation &&
                r.AType == r.BType &&
                r.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                r.ResultType == r.CType) {
              half |= r.AType == VK_COMPONENT_TYPE_FLOAT16_KHR;
              e4 |= r.AType == VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT;
            }
          }
        }
        if (half && e4 && !e4Accumulator)
          why = "missing advertised fixed 16x16 subgroup E4M3 accumulator";
        if (half && e4 && e4Accumulator) {
          if (m)
            std::snprintf(
                m->text, sizeof m->text,
                "FP8: enabled NV conversions and compatible RADV matrix "
                "shapes; EXT maintenance1/conversions=%d/%d",
                ext("VK_EXT_cooperative_matrix_maintenance1"),
                !!(maintenance && maintenance->cooperativeMatrixConversions));
          return SR_FP8;
        }
      }
    }
  }
  const auto deriv = NODE(ComputeShaderDerivativesFeaturesKHR,
                          COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR);
  bool integer = b->shaderIntegerDotProduct &&
                 ext("VK_KHR_compute_shader_derivatives") && deriv &&
                 deriv->computeDerivativeGroupLinear;
  if (m)
    std::snprintf(m->text, sizeof m->text,
                  "%s; FP8: %s; created device float8=%d coop=%d EXT "
                  "maintenance1/conversions=%d/%d",
                  integer ? "INT8"
                          : "neither: missing integer dot or KHR "
                            "computeDerivativeGroupLinear",
                  why, !!(f8 && f8->shaderFloat8),
                  !!(mx && mx->cooperativeMatrix),
                  ext("VK_EXT_cooperative_matrix_maintenance1"),
                  !!(maintenance && maintenance->cooperativeMatrixConversions));
  return integer ? SR_INT8 : SR_NONE;
} catch (...) {
  if (m)
    std::snprintf(m->text, sizeof m->text, "probe failed");
  return SR_NONE;
}
