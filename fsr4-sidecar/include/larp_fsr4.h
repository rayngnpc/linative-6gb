#pragma once
#include <vulkan/vulkan.h>
#ifdef __cplusplus
extern "C" {
#endif
#define FSR4_ABI_VERSION 2u
#define EXPORT __attribute__((visibility("default")))
/* All pointers borrowed for the call. features/extensions describe the created
 * logical device, not vkGetPhysicalDeviceFeatures2. Caller serializes context
 * access and retains context and views until recordings cannot be replayed. */
typedef struct {
  VkInstance instance;
  VkPhysicalDevice physical;
  VkDevice device;
  PFN_vkGetInstanceProcAddr gipa;
  PFN_vkGetDeviceProcAddr gdpa;
  const VkPhysicalDeviceFeatures2 *features;
  const char *const *extensions;
  uint32_t count, api;
} SrDevice;
typedef struct {
  char text[512];
} SrMessage;
enum { SR_NONE = 0, SR_INT8 = 1, SR_FP8 = 2 };
typedef struct {
  uint32_t flags, render[2], output[2];
} SrConfig;
typedef struct {
  VkImage image;
  VkImageView view;
  VkFormat format;
  uint32_t width, height;
} SrImage;
typedef struct {
  uint32_t render[2], output[2];
  float jitter[2], vectors[2], pre_exposure;
  uint32_t reset;
  /* Caller leases a unique slot until this recording cannot execute again. */
  uint32_t slot;
} SrFrame;
typedef struct SrContext SrContext;
EXPORT uint32_t larp_fsr4_version(void);
EXPORT uint32_t larp_fsr4_probe(const SrDevice *, SrMessage *);
EXPORT int larp_fsr4_create(const SrDevice *, const char *assets,
                            const SrConfig *, SrContext **, SrMessage *);
/* ABI 2 supports linear HDR/SDR only. Configure before recording. */
EXPORT int larp_fsr4_configure(SrContext *, uint32_t color_mode, SrMessage *);
EXPORT uint32_t larp_fsr4_query(const SrContext *); /* model */
/* Optional readback query after successful automatic-exposure dispatch. Borrowed
 * 2x1 R32F (current, previous); restore SHADER_READ_ONLY_OPTIMAL on the same
 * command buffer before the next dispatch. Null for external/unrecorded contexts. */
EXPORT VkImage larp_fsr4_query_exposure(const SrContext *);
/* Seven borrowed base-mip views: color/depth/motion/exposure/masks/output.
 * Sampled inputs in SHADER_READ_ONLY_OPTIMAL; storage output in GENERAL. */
EXPORT int larp_fsr4_dispatch(SrContext *, VkCommandBuffer,
                              const SrImage images[7], const SrFrame *,
                              SrMessage *);
/* Additive ABI 2 entry point. Host command-recording time, not GPU time. */
typedef struct { uint64_t conversion_us, model_us, new_slot_bytes; } SrTimings;
EXPORT int larp_fsr4_dispatch_timed(SrContext *, VkCommandBuffer,
                                    const SrImage images[7], const SrFrame *,
                                    SrMessage *, SrTimings *);
EXPORT void larp_fsr4_destroy(SrContext *);
#ifdef __cplusplus
}
#endif
