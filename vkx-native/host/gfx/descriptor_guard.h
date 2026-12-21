#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace host::gfx {
// Order matches the GPU counters. Never use image capacity for a texel-buffer partition.
struct DescriptorGuard {
    enum Partition : uint32_t { Image, Sampler, Storage, UniformTexel, StorageTexel, Uniform, HeapRange, HeapLength };
    static constexpr uint32_t kSet = 4;
    static constexpr uint32_t kExpectedWordsOffset = 180;
    static constexpr uint32_t kWordsPerCounter = 8;
    uint32_t capacities[6]{};
    bool clamp = false, watch = false;
};

// Diagnostic only. Return an empty replacement for an unaffected module. Never edit cached input.
bool instrument_descriptors(const std::vector<uint32_t> &code, const DescriptorGuard &options,
                            std::vector<uint32_t> &replacement, std::string &why);
} // namespace host::gfx
