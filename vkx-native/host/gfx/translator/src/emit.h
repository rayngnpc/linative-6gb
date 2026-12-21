// Pass 2 to 5 of the design (section 4): the register pass (constants, launch values, pointer provenance), the
// refusal check of every instruction and operand form, and the SPIR-V emission of the structured program inside its
// stage shell.
#pragma once

#include "cfg.h"
#include "container.h"
#include "parts.h"

#include <xlat/translator.h>

#include <memory>
#include <vector>

namespace xlat {

enum class Shell : uint8_t {
    graphics, // the stage's own Vulkan shell (vertex, pixel): the parameter block, built-ins, inputs, outputs
    compute,  // the compute test shell (translator.h, `ComputeShell`): launch state from a buffer, results to one
};

struct EmitInput {
    const Decoded* d = nullptr;
    const Cfg* g = nullptr;
    const Structure* s = nullptr;
    Stage stage = Stage::compute;
    int wave = 64;
    Shell shell = Shell::graphics;
    const RootSig* rs = nullptr;                   // null: every launch SGPR is a raw value (instruction tests)
    const std::vector<SigElement>* isg = nullptr;  // ISG1 (null in instruction tests)
    const std::vector<SigElement>* osg = nullptr;  // OSG1
    const std::vector<ParamSlot>* slots = nullptr; // the FSSM's parameter slots (vertex, mesh: out; pixel: in)
    uint32_t mode = 0xc0;                          // the FSSM's initial MODE byte
    // build step 2: a compute program as the builder's DLL launches it (design 5.11): s[0:1] the root table's
    // address, s2 = s3 = 0, s4 the group id, v0 the thread id; no PRIV
    bool builder = false;
    uint32_t group[3] = {1, 1, 1}; // the console's group shape (FSSM +0x13c)
    uint32_t rsrc2 = 0;            // an ordinary compute program's RSRC2 (+0x138; 5.11a)
    uint32_t lds_bytes = 0;        // FSSM +0x10c
    uint32_t vgprs = 0; // the program's VGPR count (FSSM +0x110 bits 15:0; 0: no header): its allocation (movrel.cpp)
    // A pixel program with a rasteriser-ordered section (RSRC2_PS LOAD_COLLISION_WAVEID, FSSM +0x23c bit 25): the
    // overlap word follows the primitive mask, and the shell holds the section around the whole body (stage_pixel.cpp)
    bool pops = false;
    uint32_t mesh_max_vertices = 0, mesh_max_primitives = 0; // a mesh program's PSV0 (q66)
    uint32_t gs_max_vertices = 0;   // a geometry program's PSV0: the vertices it may emit (triangles in, one strip out)
    const uint32_t* code = nullptr; // the program's words (s_getpc tables)
    uint32_t code_words = 0;
    uint32_t code_end_words = 0; // the s_code_end words after them in the console's code range
    bool structure_only = false; // the control-flow-only module: every block empty, each branch on an opaque bit
    bool table_blocks = false;   // 5.12's uniform blocks (Input::table_blocks)
    bool mesh_capture = false;   // Input::mesh_capture
    uint8_t mesh_split = 0;      // Input::mesh_split
    bool device_flushes_denormals = false;               // section 6: Input::device_flushes_denormals
    bool device_fma = false;                             // Input::device_fma
    bool device_float16 = false;                         // Input::device_float16
    bool device_float16_szinp = false;                   // Input::device_float16_szinp
    bool device_contracts_const_mul = false;             // Input::device_contracts_const_mul
    bool device_f2i_saturates = false;                   // Input::device_f2i_saturates
    bool device_log2_edges_exact = false;                // Input::device_log2_edges_exact
    bool device_pack_half_rtz = false;                   // Input::device_pack_half_rtz
    bool device_shift_add_carry_wrong = false;           // Input::device_shift_add_carry_wrong
    bool device_quad_divergent_implicit_lod = false;     // Input::device_quad_divergent_implicit_lod
    bool device_storage_8_16bit = false;                 // Input::device_storage_8_16bit
    bool loop_guard = false;                             // tests: Input::loop_guard
    bool loop_guard_faults = false;                      // Input::loop_guard_faults (ignored under loop_guard)
    bool unwritten_sampler_faults = false;               // Input::unwritten_sampler_faults
    uint32_t program_id = 0;                             // Input::program_id
    bool count_lookups = false;                          // Input::count_lookups
    bool direct_addresses = false;                       // Input::direct_addresses
    bool exact_intersection = false;                     // Input::exact_intersection
    bool native_ray_query = false;                       // Input::native_ray_query
    bool device_ray_tracing_position_fetch = true;       // Input::device_ray_tracing_position_fetch
    bool native_ray_query_canonical_leak_plug = true;    // Input::native_ray_query_canonical_leak_plug
    bool reuse_ray_query = false;                        // Input::reuse_ray_query
    const DebugOptions* debug = nullptr;                 // Input::debug (null: none)
    bool dual_src_blend = false;                         // Input::dual_src_blend
    bool quad_sample_mask = false;                       // Input::quad_sample_mask
    uint8_t full_precision_rt_mask = 0;                  // Input::full_precision_rt_mask
    bool prune_outputs = false;                          // Input::prune_outputs
    InterfaceWords live_outputs;                         // Input::live_outputs
    std::span<const CbvWordFact> cbv_words;              // Input::cbv_words, canonical (sorted, unique)
    std::span<const UserDataConstFact> user_data_consts; // Input::user_data_consts, canonical (sorted, merged)
    std::span<const CBufferConstFact> cbuffer_consts;    // Input::cbuffer_consts, canonical (sorted, merged)
    bool auto_cbv_ubo = false;                           // Input::auto_cbv_ubo
    std::span<const CbvUboFact> cbv_ubo_slots;           // Input::cbv_ubo_slots, canonical (sorted, unique)
    bool auto_buf_ssbo = false;                          // Input::auto_buf_ssbo
    std::span<const BufSsboFact> buf_ssbo_slots;         // Input::buf_ssbo_slots, canonical (sorted, unique)
    bool fast_f16_cvt = false;                           // Input::fast_f16_cvt
    bool fast_fp_ftz = false;                            // Input::fast_fp_ftz
    bool batched_compute_dispatch = false;               // Input::batched_compute_dispatch
    bool has_buffer_profile = false;                     // Prior to merging the host facts with static declarations
    bool aligned_wide_loads = false;                     // Input::aligned_wide_loads
    TargetCaps caps;                                     // Input::caps
    uint8_t fast_math = 0;                               // Input::fast_math
    bool static_no_uav = false;                          // PRIV+FSSM-proven zero UAVs in shader
    const FssmResources* fssm_res = nullptr;             // FSSM static resource & per-PC descriptor load table
    uint32_t subgroup_size = 0;            // compute convergent form: Input::subgroup_size (0 = 32, or 64 for wave64)
    uint32_t mesh_preferred_workgroup = 0; // Input::mesh_preferred_workgroup (0 = 128)
    native_buf::NativeBufferCaps native_buffer_caps; // Input::native_buffer_caps
};

// The rasteriser-ordered section's launch (stage_pixel.cpp): every wave starts as the console starts one that overlaps
// no earlier wave. The overlap word has bit 31 clear (no overlap), this wave's id 1 in bits 9:0, the newest overlapped
// wave's id 0 in bits 25:16 and packer 0 in bits 29:28; src_pops_exiting_wave_id (decode.h kPopsExiting) reads 1:
// every earlier wave has left. The programs' wait ends once the exiting id less this wave's passes the newest
// overlapped's less this wave's, so it is passed at once, whether exec is empty or not.
constexpr uint32_t kPopsOverlap = 1, kPopsExitingWave = 1;

// GFX10.3 image format numeric class (design 5.3; Mesa gfx10-rsrc.json GFX10_FORMAT enum, 9-bit field in T# word 1
// bits 28:20): 0 float/unorm/snorm/srgb/bc, 1 signed integer, 2 unsigned integer. Buckets of 64 format ids:
//   UINT: {5,11,18,20,27,34,41,48,54,60,62}, {69,72,75}, {142,144,145,149,153}, {},
//   {266,268,270,272,274,276,278,280,282,284,290} SINT: {6,12,19,21,28,35,42,49,55,61,63}, {70,73,76}, {}, {}, {291}
inline constexpr uint64_t kGfx10UintMask[5] = {0x5041020408140820ull, 0x920ull, 0x2234000ull, 0ull, 0x415555400ull};
inline constexpr uint64_t kGfx10SintMask[5] = {0xa082040810281040ull, 0x1240ull, 0ull, 0ull, 0x800000000ull};

inline uint8_t gfx10_format_class(uint32_t fmt) {
    const uint32_t b = (fmt & 0x1ffu) >> 6, k = fmt & 63u;
    if (b < 5) {
        if ((kGfx10UintMask[b] >> k) & 1u)
            return 2;
        if ((kGfx10SintMask[b] >> k) & 1u)
            return 1;
    }
    return 0;
}

// The control-flow-only module (every block empty, each conditional branch on a bit of a push constant).
bool emit_structure_only(const Cfg& g, const Structure& s, Output& out);

// The generated rect-list stage (design 5.8): a geometry program for the given vertex-program outputs.
bool emit_rect_stage(const std::vector<Element>& vs_outputs, Output& out);

// The fixed location table of design section 4 ("Stage linking"): -1 for a semantic without a location.
int location_of(const std::string& semantic, uint32_t index);
Element sig_element(const SigElement& e, uint32_t loc);

} // namespace xlat
