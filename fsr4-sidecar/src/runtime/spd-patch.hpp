#pragma once
#include "assets/assets.hpp"
#include <vector>

namespace fsr4runtime {
// This is an instruction patch for one verified GLSL450 module (INT8 and FP8
// alias the same payload). IDs below are from spirv-dis --raw-id of that hash.
inline std::vector<uint32_t> patchSpd(const std::vector<uint32_t>& src) {
    auto verify = [](const auto& words, const char* hash) {
        fsr4assets::verifySha256({reinterpret_cast<const uint8_t*>(words.data()),
                                  words.size() * sizeof(uint32_t)}, hash);
    };
    verify(src, "d6a01100a56327713d2f7c1a768e41f8a31f2cadce5f37b7dac81630722ff5a2");
    constexpr uint32_t device = 40, workgroup = 43; // existing scope constants: 1 and 2
    constexpr uint32_t image = 1485, image_and_shared = 1486; // new semantics IDs
    std::vector<uint32_t> out(src.begin(), src.begin() + 5);
    out[3] = image_and_shared + 1; // ID bound
    uint32_t block = 0;
    for (size_t i = 5; i < src.size();) {
        const auto n = src[i] >> 16, op = src[i] & 0xffff;
        if (op == 54) { // before OpFunction: OpConstant %uint (AcquireRelease | ImageMemory [| WorkgroupMemory])
            out.insert(out.end(), {0x4002b, 6, image, 0x808, 0x4002b, 6, image_and_shared, 0x908});
        }
        auto at = out.size();
        out.insert(out.end(), src.begin() + i, src.begin() + i + n);
        if (op == 71 && (src[i+1] == 15 || src[i+1] == 19 || src[i+1] == 23 || src[i+1] == 26)) {
            // Same descriptor-buffer remap as the model: sampled set 0, storage set 3, binding 0.
            if (src[i+2] == 34) out[at+3] = src[i+1] == 15 ? 0 : 3;
            if (src[i+2] == 33) out[at+3] = 0;
        }
        if (op == 248) block = src[i+1]; // OpLabel
        if (op == 248 && block == 1436) {
            // Uniform workgroup rendezvous BEFORE electing the counter lane:
            // every producer's coherent mip store happens before the leader's release.
            out.insert(out.end(), {0x400e0, workgroup, device, image}); // OpControlBarrier
        }
        if (op == 234) out[at+5] = image; // Device OpAtomicIAdd chains all groups' releases/acquires.
        if (op == 224 && block == 1438) {
            // Fan out the leader's acquire AND its shared counter result before
            // branching: all lanes of the last group can now read the partials.
            out[at+2] = device;
            out[at+3] = image_and_shared;
        }
        i += n;
    }
    verify(out, "b8cc9016e9acd21134236fae7e3112731488c6e3c9ef59dd56b3dafa42d6260a");
    return out;
}
} // namespace fsr4runtime
