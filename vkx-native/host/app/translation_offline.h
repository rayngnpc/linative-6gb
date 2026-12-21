#pragma once

// The translation provider's core without a device or a pipeline: what host/app translation.cpp in the shared port
// does for one program (build_xlat_input, the payload fallback, the refusal text with every operation the program
// lacks), against a fixed device profile instead of a gfx::TranslationContext. Phase 1's census and, later, the
// prepare pass use it; the run's provider (caching, overrides, device facts) comes with device start.

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace vkx::xlat_offline {

// The device facts a translation depends on (the subset of gfx::TranslationContext with no pipeline in it).
struct DeviceProfile {
    const char* name = "portable";
    bool flushes_denormals = false;
    uint32_t mesh_preferred_workgroup = 0;
    uint32_t max_push_data = 0;
    bool contracts_const_mul = false, f2i_saturates = false, log2_edges_exact = false;
    bool minmax_orders_zero = false, raw_access_chains = false;
    bool pack_half_rtz = false;
    uint32_t shift_add_carry_wrong = 0; // the probe's mask; nonzero turns the carry guard on
    bool fma = false;
    bool float16 = false;
    bool float16_szinp = false;
    bool quad_divergent_implicit_lod = false;
    bool storage_8_16bit = false;
    bool native_ray_query = false;
    bool subgroup_partitioned = false;
    bool vulkan_memory_model = false;
    bool compute_shader_derivatives = false;
    // Extension and feature names this device enables (nullptr-terminated); a translation needing one it lacks is
    // refused by name, as the provider does.
    const char* const* enables = nullptr;
};

const DeviceProfile& portable_profile();
const DeviceProfile& nvidia_profile(); // nominal profile; override measured facts for comparisons

struct Result {
    bool translated = false;
    int stage = -1;          // xlat::Stage, or -1 when refused before a description
    uint32_t payload = 0;    // the payload translated (1 falls back to 0 on a one-payload container)
    uint32_t instructions = 0;
    std::vector<uint32_t> spirv;
    uint64_t key[2] = {}; // xlat::Output::key: the content key a translation cache files it under
    // The description sidecar text of the translation (the shared port's xlat tool format_desc_sidecar, compact:
    // the key line, then leftovers, samplers, inputs, outputs, CBV and SSBO slots). Empty when refused.
    std::string desc;
    std::string reason;      // xlat reason name, or "device-lacks"
    uint32_t offset = 0;
    std::string detail;      // the provider's refusal text
    std::string needs;       // extensions and features the translation declares
};

// One container through the translator (thread-safe: one translator per calling thread).
Result translate(std::span<const uint8_t> container, uint64_t hash, uint32_t payload, const DeviceProfile& device);

// The number of FSSM payloads in a container (0 when it does not parse).
uint32_t payload_count(std::span<const uint8_t> container);
// How many of the container's payloads have code a code patch record describes (code_patches/code_patch_table.h),
// and how many of those parse_container() patched (the record names this container). candidates > applied: the same
// code in a container no record names, left as it is.
void code_patch_counts(std::span<const uint8_t> container, uint32_t& candidates, uint32_t& applied);

// translate_qsm_pair against two translate() calls, for one container (CPU only). For each of the plain and the
// dual-source-blend input (dual only when `dual`), the plain and quad-sample-mask outputs of both paths are compared
// field by field (SPIR-V, keys, instructions, refusal, description). mode 0 compares and times both paths (their order
// alternating with `order`), 1 times the two translate() calls only, 2 times the pair only.
struct QsmPairCheck {
    bool pixel = false;      // the plain translation is a pixel program, translated or refused (else nothing ran)
    uint32_t compared = 0;   // input pairs compared (mode 0)
    uint32_t identical = 0;  // of those, every field equal on both outputs
    std::string first_diff;  // the first field that differed
    double separate_us = 0;  // two translate() calls (plain + quad-sample-mask), summed over the inputs timed
    double pair_us = 0;      // translate_qsm_pair over the same inputs
};
QsmPairCheck qsm_pair_check(std::span<const uint8_t> container, uint64_t hash, uint32_t payload,
                            const DeviceProfile& device, int mode, bool dual, unsigned order);

const char* stage_name(int stage);

} // namespace vkx::xlat_offline
