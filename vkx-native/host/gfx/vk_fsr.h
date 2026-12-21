#pragma once
#include <memory>
#include <mutex>
#include <string>
#include <vulkan/vulkan.h>

namespace host::gfx {
struct DlssEvaluateDesc;
struct DlssSrEvalParams;
struct FsrContext;
struct FsrDevice;

// Snapshot the *enabled* feature chain before vkCreateDevice's stack frame goes
// away.
std::shared_ptr<FsrDevice> fsr_device(VkInstance instance, VkPhysicalDevice physical, VkDevice device,
                                      const VkDeviceCreateInfo& ci, const std::string& library,
                                      const std::string& assets);
// Third-party providers use the same checked FFX dispatch and FSR 3.1 fallback.
void fsr_set_external(FsrDevice&, uint32_t provider, float scale, const std::string& folder,
                      VkQueue queue, std::mutex& submit);
// At Close, reserve the conversion planes and pipelines for the held image
// formats and maximum render rectangle, not each DRS step.
std::shared_ptr<FsrContext> fsr_prepare(FsrDevice& device, const DlssEvaluateDesc& op);
bool fsr_has_external(const FsrContext&);
// Submission-thread fixture check: creation alone does not prove execution.
uint64_t fsr_external_dispatches(const FsrContext&);
bool fsr_uses_model(const FsrContext&);
void fsr_forget(FsrDevice& device, uint64_t id);
// On the submission thread only. Retain the returned slot until this submission
// retires.
std::shared_ptr<void> fsr_record(const std::shared_ptr<FsrContext>& ctx, VkCommandBuffer cmd,
                                 const DlssEvaluateDesc& op, const DlssSrEvalParams& images, bool& four, bool* external = nullptr);
} // namespace host::gfx
