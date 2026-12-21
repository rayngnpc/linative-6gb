// The start-up denormal probe: whether the device flushes 32-bit float denormals to zero, as the console does. A
// device may flush without advertising shaderDenormFlushToZeroFloat32 (the RTX 5080 and llvmpipe do), so it is
// measured: a multiply and an add whose exact results are denormal, and a denormal input multiplied by 2^100. The
// translator emits a cheaper multiply when told the device flushes (xlat::Input::device_flushes_denormals).
// The same dispatch measures whether the device's compiler fuses a multiply by a power-of-two constant with an add in
// spite of NoContraction (RADV does): FLT_MAX * 4.0 + -inf is NaN rounded twice and -inf fused
// (xlat::Input::device_contracts_const_mul).
// It also measures how PackHalf2x16 rounds (RADV's packs toward zero: xlat::Input::device_pack_half_rtz), and whether
// a scalar add whose carry is used gets the carry right when one operand is a shift by 1 to 4 (ACO's s_lshlN_add_u32
// fold counts the bits the shift dropped: xlat::Input::device_shift_add_carry_wrong).

#include "diag/diag.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "gfx/denormal_probe_words.h"
#include "gfx/vk_backend.h"

namespace host::gfx {

namespace {

constexpr uint32_t kSpirv[] = {
#include "denormal_probe_comp.inc"
};

// Exact results of the first three: 2^-127, 2^-127 (both denormal: 0x00400000), 2^-27.
constexpr uint32_t kExact[3] = {0x00400000, 0x00400000, 0x32000000};
constexpr uint32_t kProbeWords = probe_words::kCount;

inline bool is_f32_nan(uint32_t bits) noexcept {
    return (bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0u;
}

} // namespace

bool VkDeviceContext::probe_denormals() {
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = sizeof(uint32_t) * kProbeWords;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkShaderModule mod = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    void* map = nullptr;
    bool ok = vkCreateBuffer(device_, &bci, nullptr, &buf) == VK_SUCCESS;
    if (ok) {
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device_, buf, &req);
        VkMemoryAllocateFlagsInfo fl{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        fl.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &fl};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        ok = ai.memoryTypeIndex != UINT32_MAX &&
             gpu_memory_.card().allocate(memory::MemClass::Internal, ai, &mem) == VK_SUCCESS &&
             vkBindBufferMemory(device_, buf, mem, 0) == VK_SUCCESS &&
             vkMapMemory(device_, mem, 0, VK_WHOLE_SIZE, 0, &map) == VK_SUCCESS;
    }
    if (ok) {
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mi.codeSize = sizeof kSpirv;
        mi.pCode = kSpirv;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.pName = "main";
        ci.layout = program_layout_;
        ok = vkCreateShaderModule(device_, &mi, nullptr, &mod) == VK_SUCCESS &&
             (ci.stage.module = mod, vkCreateComputePipelines(device_, pipeline_cache_, 1, &ci, nullptr, &pipe)) ==
                 VK_SUCCESS;
    }
    if (ok) {
        uint32_t words[kProbeWords];
        probe_words::fill(words);
        std::memcpy(map, words, sizeof words);
        VkBufferDeviceAddressInfo bai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        bai.buffer = buf;
        const probe_words::Push push{vkGetBufferDeviceAddress(device_, &bai), probe_words::kShiftAddA,
                                     probe_words::kShiftAddB};
        ok = run_now([&](VkCommandBuffer cmd) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vkCmdPushConstants(cmd, program_layout_, VK_SHADER_STAGE_ALL, 0, sizeof push, &push);
            vkCmdDispatch(cmd, 1, 1, 1);
        });
    }
    uint32_t got[kProbeWords] = {};
    if (ok) {
        std::memcpy(got, map, sizeof got);
        std::memcpy(caps_.denormal_probe, got + 8, sizeof caps_.denormal_probe);
        caps_.minmax_orders_zero = got[43] == 1u;
    }
    const uint32_t contraction = got[11];
    if (pipe)
        vkDestroyPipeline(device_, pipe, nullptr);
    if (mod)
        vkDestroyShaderModule(device_, mod, nullptr);
    if (buf)
        vkDestroyBuffer(device_, buf, nullptr);
    if (mem)
        gpu_memory_.card().free(mem);
    if (!ok) {
        char q[128];
        DIAG(gpu_init_failed, "type=denormal_probe why=probe_failed gpu=%s",
             diag::quote(q, sizeof q, gpu_name_.c_str()));
        return false;
    }
    // Flushing: all three zero (either sign). Preserving: all three exact. Anything else is neither, and stops.
    bool zero = true, exact = true;
    for (int i = 0; i < 3; ++i) {
        zero &= (caps_.denormal_probe[i] & 0x7fffffffu) == 0;
        exact &= caps_.denormal_probe[i] == kExact[i];
    }
    if (!zero && !exact) {
        char q[128];
        DIAG(gpu_init_failed, "type=denormal_probe why=ambiguous_denormals gpu=%s mul=%#x add=%#x scale=%#x",
             diag::quote(q, sizeof q, gpu_name_.c_str()), caps_.denormal_probe[0], caps_.denormal_probe[1],
             caps_.denormal_probe[2]);
        return false;
    }
    caps_.flushes_denormals = zero;
    // Rounded twice: a NaN (the sum starts as 0, so a dispatch that wrote nothing cannot pass). Fused: -inf.
    const bool twice = (contraction & 0x7f800000u) == 0x7f800000u && (contraction & 0x7fffffu);
    if (!twice && contraction != 0xff800000u) { // neither: the guarded form is right either way
        char q[128];
        DIAG(gpu_degraded, "type=denormal_probe why=unexpected_contraction gpu=%s bits=%#x",
             diag::quote(q, sizeof q, gpu_name_.c_str()), contraction);
    }
    caps_.contracts_const_mul = !twice;
    // Hardware F2U/F2S saturation matching RDNA2 v_cvt_u32_f32 / v_cvt_i32_f32 bit-for-bit on all edge cases:
    // NaN -> 0, out-of-range -> [0, UINT32_MAX] / [INT32_MIN, INT32_MAX].
    caps_.f2i_saturates = got[22] == 0u && got[23] == 0u && got[24] == 0u && got[25] == 0u && got[26] == 0xffffffffu &&
                          got[27] == 0xffffffffu && got[28] == 0x80000000u && got[29] == 0u && got[30] == 0u &&
                          got[31] == 0x80000000u && got[32] == 0x80000000u && got[33] == 0x7fffffffu &&
                          got[34] == 0x7fffffffu && got[35] == 0x7fffffffu;
    // Hardware GLSL Log2 edge behavior matching RDNA2 v_log_f32:
    // +0/-0/+denorm/-denorm -> -inf, negative/NaN -> NaN, +inf -> +inf.
    caps_.log2_edges_exact = got[36] == 0xff800000u && got[37] == 0xff800000u && is_f32_nan(got[38]) &&
                             is_f32_nan(got[39]) && got[40] == 0x7f800000u && got[41] == 0xff800000u &&
                             got[42] == 0xff800000u;
    // PackHalf2x16 toward zero: the translator never takes it for round to nearest, and needs no step toward zero
    // after it. Neither answer: the translator keeps the forms that hold for any rounding within one unit.
    const probe_words::PackHalf pack = probe_words::pack_half_rounding(got[probe_words::kPackHalfOut]);
    caps_.pack_half_rtz = pack == probe_words::PackHalf::toward_zero;
    if (pack == probe_words::PackHalf::other) {
        char q[128];
        DIAG(gpu_degraded, "type=denormal_probe why=unexpected_pack_half gpu=%s bits=%#x",
             diag::quote(q, sizeof q, gpu_name_.c_str()), got[probe_words::kPackHalfOut]);
    }
    // A wrong carry moves a 64-bit address by 4 GiB: the translator guards the pattern where this is nonzero
    // (xlat::Input::device_shift_add_carry_wrong).
    caps_.shift_add_carry_wrong = probe_words::shift_add_wrong(got);
    if (caps_.shift_add_carry_wrong) {
        char q[128];
        DIAG(gpu_degraded, "type=denormal_probe why=shift_add_carry gpu=%s wrong=%#x",
             diag::quote(q, sizeof q, gpu_name_.c_str()), caps_.shift_add_carry_wrong);
        // GFX_CARRY_GUARD=0 leaves the pattern unguarded, to measure what the guard costs in frame time; the line
        // above still names the measured mask, and translations are keyed as on a device whose carry is right.
        if (const char* e = std::getenv("GFX_CARRY_GUARD"); e && e[0] == '0' && e[1] == '\0') {
            DIAG(gpu_degraded, "type=denormal_probe why=carry_guard_off gpu=%s wrong=%#x",
                 diag::quote(q, sizeof q, gpu_name_.c_str()), caps_.shift_add_carry_wrong);
            caps_.shift_add_carry_wrong = 0;
        }
    }
    return true;
}

bool VkDeviceContext::flushes_denormals() const {
    ensure_denormal_probe();
    return caps_.flushes_denormals;
}

bool VkDeviceContext::contracts_const_mul() const {
    ensure_denormal_probe();
    return caps_.contracts_const_mul;
}

bool VkDeviceContext::f2i_saturates() const {
    ensure_denormal_probe();
    return caps_.f2i_saturates;
}

bool VkDeviceContext::log2_edges_exact() const {
    ensure_denormal_probe();
    return caps_.log2_edges_exact;
}

bool VkDeviceContext::pack_half_rtz() const {
    ensure_denormal_probe();
    return caps_.pack_half_rtz;
}

uint32_t VkDeviceContext::shift_add_carry_wrong() const {
    ensure_denormal_probe();
    return caps_.shift_add_carry_wrong;
}

bool VkDeviceContext::minmax_orders_zero() const {
    ensure_denormal_probe();
    return caps_.minmax_orders_zero;
}

const uint32_t (&VkDeviceContext::denormal_probe_results() const)[3] {
    ensure_denormal_probe();
    return caps_.denormal_probe;
}

} // namespace host::gfx
