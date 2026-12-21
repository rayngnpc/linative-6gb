#pragma once
#include "gfx/ngx_dlss.h"
#include <array>

namespace host::gfx {
// This context never owns a queue. Only the ordered presentation producer
// records with it. Keep the returned lease in that submission's Retire entry.
class AmdFg {
    void *handle_ = nullptr;
    std::array<std::weak_ptr<void>, 4> slots_;
    uint32_t rw_, rh_, w_, h_;
    VkFormat format_;
    uint64_t previous_ = 0;
    bool first_ = true, hudless_ = false, failed_ = false;
    AmdFg(uint32_t rw, uint32_t rh, uint32_t w, uint32_t h, VkFormat fmt)
        : rw_(rw), rh_(rh), w_(w), h_(h), format_(fmt) {}

  public:
    ~AmdFg();
    AmdFg(const AmdFg &) = delete;
    AmdFg &operator=(const AmdFg &) = delete;
    static bool supported();
    static std::shared_ptr<AmdFg> create(VkPhysicalDevice, VkDevice, uint32_t rw, uint32_t rh, uint32_t w, uint32_t h,
                                         VkFormat format);
    std::shared_ptr<void> record(VkCommandBuffer, const DlssFgEvalParams &, float ms, float meters, std::string &);
};
} // namespace host::gfx
