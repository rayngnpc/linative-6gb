// The translator from the console's GPU machine code (AMD RDNA2, gfx1013) to SPIR-V: the library's public entry.
//
// Callers: the graphics layer's pipeline creation (device slots 86 and 62, `prebuild_*_pipeline`) and the offline
// tool over the whole archive. Several threads translate at once: each owns one `Translator`, which holds that
// thread's working storage and nothing else; there is no global state and no lock.
//
// What a translation depends on: the container's bytes and the payload index, nothing about the pipeline (design,
// section 4). The same input always gives the same words, so `Output::key` is a content key for a cache.
//
// The binding contract the output is written to is the settled one (native/areas/design/translator.md, section 5);
// what the layer must supply is in `Description`. A program the library does not handle is refused, loudly: the
// output then carries no words, and the refusal names the reason, the byte offset and the instruction.
#pragma once

#include "native_buffer_abi.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace xlat {

// Changes whenever the output for some input can change (the table of image-array bindings included).
// Bumped whenever the emitted SPIR-V or Description changes for any live stage (invalidates PipelineBinaryStore,
// prebuild records, and content keys). v27: export_vertex and geometry switched to the rebuilt IR path;
// v28: COLOR0/COLOR1 packed into locations 14/15 (TEXCOORD14/15 -> 16/17) and vertex stage switched to the IR path;
// v29: B-S1 NonUniform decoration on OpSampledImage and A-S1 loop-guard check on image/LDS effects (46 vertex modules);
// v30: pixel stage switched to the rebuilt IR path (waterfall,masks,exec,uniformity,fold,quad), two-leg B-S2 implicit
//      LOD rule, single-load WorkgroupAny reduction, explicit-level sampled-image uniformity, and guarded waterfall
//      SLoad/SBufferLoad;
// v31: mesh stage switched to the rebuilt IR path (waterfall,masks,exec,uniformity,lds,fold,regions), Aligned 16/8 on
//      4-word and 2-word PSB loads/stores, and native 8-/16-bit PSB stores under device_storage_8_16bit;
// v32: skip pixel implicit-LOD texture samples on all-inactive quads via OpGroupNonUniformQuadAnyKHR;
// v33: compute stage switched to the rebuilt IR path (waterfall,masks,exec,uniformity,fold,lds,regions,outline);
// v34: dominator-tree SPIR-V value numbering and read-only / intra-block load CSE (spv_gvn.cpp);
// v35: formatted-load plain fastpath hoisted into DontInline helper past 1,000 live sites (22813);
// v36: single-wave compute lockstep region elimination and own-half ballot promotion;
// v37: WorkgroupLockstep mesh LocalSize 32 packing (zero-exchange + non-loop GU lane-0 ReadFirstLane) and mesh GU
//      own-bits ballot promotion;
// v38: compute outline gate, constant-offset sbuffer_load, and WaveModeDecision preservation;
// v39: dead code-table elimination, fmt_lut OpSwitch, Phi slot colouring, and v39 runtime wins;
// v40: ROBDD short-circuit decision-DAG collapse (pass_shortcircuit);
// v41: pass_fold finite/FNZ dataflow (IF_FmulFnz), shared general FMulLegacy helper, constant-width IBfeU/IBfeS,
//      and spv_gvn literal/identity folding, bitcast roundtrips, single-join OpPhi promotion, linear block fusion,
//      backward pure DCE, unused literal pruning, and portable flush-known / flush-helper.
// v46: RDNA2 scalar-unit hoisting out of divergent arms (spv_hoist.cpp: bounds-checked scalar PSB loads hoisted with
//      their address before divergent selections); loop-latch continue constructs and depth-reducing single-iteration
//      OpLoopMerge break scopes (spv_emit_cfg.cpp: keeps TL_PS nesting depth <= 10, eliminating SM120 B0..B11 barrier
//      spills and in-loop WARPSYNC.ALL deadlocks).
// v47: RDNA2 scalar hoisting / loop-latch continue refinement.
// v48: Native FPS wave (Tracks A + B + C + F): correlated-edge dead-arm mem2reg, boolean/OpPhi DCE, and
//      non-overlapping slot colouring (spv_gvn.cpp); single-merge OpSwitch image-class dispatch, v4 gather/load
//      coalescing, wave-uniform under_exec elision, and formatted-load/PSB lowering tightening (spv_image/spv_mem);
//      expanded native VK_KHR_ray_query traversal, sw BVH scratch reduction, and wave64 cross-half barrier elision
//      (pass_rayquery/spv_bvh/spv_wave); general AMD wave/quad un-scalarizer pass and Case-1 lockstep algebraic
//      implication/Phi-depth widening (pass_unscalarize/pass_lockstep).
// v49: Phase 1 + Phase 2A Native 60 FPS wave: native Blackwell RT Core coverage 17/39 -> 34/39 default & 39/39
//      opt-in leak-plug (nested bvh32, hybrid bit-OR argmin, monotone candidate counters, dead-VGPR carryover);
//      Track F2 wave/quad un-scalarizer & Case-2 lockstep widening, native pixel Scope::Quad uniformity, constant
//      FClass/FMin/FMax folds; Phase 1B entry-loop range-cache hardening; Phase 2 static image-class lattice &
//      compact typed dispatch; Phase 2A buffer lowering (known-bits/active-exec alignment, zero-span OOB reads,
//      fixed-format fast paths for all 77 GFX10 formats, canonical direct-root V# hoisting).
// v50: Phase 2B + v49 Shader Diet wave: hardware bounded SSBO (set 2 binding 7), uniform/storage texel buffers
//      (bindings 8/9), 128-bit V# witness table (binding 10), and push-constant zero_span_addr (byte 128) wired
//      across compute/vertex/pixel shells & buffer lowering; Diet Rank #1 loop live-range shortening (remat,
//      post-loop sinking, hoist-CSE scoping, conditionally-initialized Function-var mem2reg -> 0 fvars); Diet
//      Rank #3 direct-root T# image-class fact hook; Diet Rank #5 dead inactive-lane LaneSelect/Select collapse
//      & exact finite-interval FMulLegacy elimination.
// v51: Stage 6B-3 general EXEC-branch & WorkgroupLockstep mask optimizations: lifted-branch masking in LaneForm /
//      HalfForm / agrees_off_mask_local enabling non-GU WorkgroupLockstep half_local SESE lifting (compute & mesh)
//      and multi-round nested SESE lifting in SubgroupConvergent, plus WorkgroupLockstep lane-only Ty::Mask lowering
//      to OpTypeBool (eliminating redundant half-local ballots, 64-bit mask replication/shifts, and wide mask Phis).
// v52: Stage 3B + Stage 3A-1: state-disjoint Function-slot coalescing, pruned-IDF cross-state kill fences, dead
//      inactive-lane OpSelect elimination, and loop-phi live-range tightening (spv_gvn/loop_phi_kill); expanded
//      native VK_KHR_ray_query for nested bvh32 candidate-test loops (NestedBvh32Cand) and guest TLAS+0x30 root
//      elimination via xlat.rt.tlas_lookup (20/64 100%-native RT shaders, 100% zero-or48).
// v53: NVIDIA SM120 Structural Decompiler + Full Descriptor-Metadata PGO Wave (Tracks 2/3/4/5/7A/7B/7C/8A/8B):
//      deep 64-round EXEC cascade lifting + backward predicated demand least-fixpoint + post-execbranch cleanup;
//      expanded v_mul_legacy_f32 finite proofs + L1_fp_or unproved lowering + UNORM/SNORM buffer-meta finiteness;
//      Wave64 half_form chaining, mask/popcnt simplify, ballot fusion, integer DPP -> OpGroupNonUniform REDUX,
//      FP32 5-stage ShuffleXor min/max, pass_regions Select(MaskAny) unwrapping, and BroadcastFirst -> SM120 R2UR;
//      2-accumulator bit-slice constant EXEC cascade lookup; full direct-root buffer/image metadata specialization
//      ABI & lowering; pixel post-lockstep exec+fold; packed mesh shell subgroup LICM fence & no-op export diet;
//      DontInline v_ladder/SSA-cache isolation & monolithic splitter OpPhi guard + opt-in XLAT_OUTLINE_COLD.
// v54: Closest-dominator TLAS+0x30 root-load matching in pass_rayquery (eliminating all 45 surviving guest TLAS+0x30
//      RangeTable loads across 11 multi-site RT shaders -> 0/64 RT shaders with guest TLAS header fallbacks).
// v55: Entry-range ICmp + first-iteration dead-back-edge folding (pass_fold) and H8 bounded per-thread induction loop
//      evaluation, loop-exit barrier hoisting, contradicts() LaneSelect peeling, and De Morgan complement resolution
//      (pass_lds): eliminates spurious in-loop sync barriers, WorkgroupAny lockstep wrappers, runtime LDS bounds
//      checks, and entry zero-init loops on strided tile-preload compute shaders (24502/24511/23511/23510/24468).
// v56: Signed/unsigned min3/max3/med3/smin/smax unsigned range tracking (pass_uniformity) and co-inductive
//      unscalarized b1<->Mask implication with contrapositive MaskAndN2/LNot in pass_origins: proves all 27/27 LDS
//      bounds & eliminates sync_sg on 22790 and eliminates both in-loop code-table RangeTable fallbacks on
//      23511 (-50.2% GPU time) and 23510 (-26.3% GPU time).
// v57: Description::input_words (the interface words a pixel translation loads) and opt-in Input::prune_outputs
//      (vertex/mesh programs write only the linked pixel program's words; generic emission unchanged).
// v59: Description::cbv_word_slots (entry-block constant-buffer words deciding a branch) and opt-in Input::cbv_words
//      (GPU-guarded copy specialized on observed words; generic emission unchanged).
// v60: the Checkpoint D translator optimizations default ON as typed Input fields (no environment reads in the
//      library): canonical native ray-query leak plug, fast v_mul_legacy, native pixel quad masks, live-bit
//      rematerialization, per-wave compute host workgroups; Output::key also covers compute_shell and dual_src_blend.
// v61: predicate solver cyclic-Phi soundness fix (held_across_phi() in ir_pred.h, 5d12bc899): changed 54 of 26,762
//      corpus modules (0 in the 1,197-program sample; all 54 validated with spirv-val --scalar-block-layout).
// v62: the scalar, buffer and global memory accesses are translated through the Low dialect (Input::low_families
//      has kLowBuf by default; proven against the old writer over the 26,762 corpus programs in four
//      configurations: no new refusal, descriptions equal, every module valid), and the lockstep pass's predicate
//      solver is ir_pred.h's.
// v63: image accesses (sample, gather, load, store, atomic, resinfo) are translated through the Low dialect
//      (Input::low_families has kLowBuf | kLowImg by default; proven over the 26,762 x 4-config corpus with 0 new
//      refusals, 0 desc diffs, 0 invalid SPVs), legacy spv_image High-IR writers deleted, and TargetCaps::
//      vulkan_memory_model covers coherent storage images via per-access MakeTexelAvailable/Visible/NonPrivateTexel.
// v64: promote Translator v2 optimization bundle unconditionally ON and retire all 15 temporary opt-in booleans
//      (Stage 5 folding/FNZ/LDS, Low-IR opt, Blackwell GVN/memory/mesh/RT-resolve diet, Wave/EXEC/per-lane RayQuery,
//      front-end metadata/provenance, RDNA2 uplift/masks, lane-only
//      mask/hot-sink/uniform-remat/ballot-masks/div-remat), plus host default-ON subgroup_partitioned,
//      vulkan_memory_model, and compute_shader_derivatives.
// v65: retire 4 Checkpoint D flags unconditionally ON (fast_mul_legacy, pixel_quad_masks, remat_live_bits,
//      enable_wave_groups), promote 4 provably bit-exact Wave M-S optimizations unconditionally ON
//      (mem_disjoint_fast_slow, pixel_per_lane_exec, non_code_global_load, range_table_preserve_align), delete 6
//      redundant/regressive Wave M-S flags (fast_fp_contraction, gvn_bounded_const_load, exec_sload_lor_demand,
//      gvn_local_addr_ops, cold_fmt_dont_inline, sbuf_guard_tiers), and fix LdsPass::lanes_may loop_b1_subst
//      shadowing + pass_exec_branch/pass_exec_demand 100%-covered MaskEntry if-else narrowing.
// v66: local data share accesses (ds_read / ds_write / ds atomics) are translated unconditionally through the
//      Low dialect (proven over the 26,762 corpus in default + RTX/VMM/untyped/assume configs: 0 refusals,
//      0 spirv-val errors, 63/63 u10_lds forms on llvmpipe+RTX 5080, 0 NVuc regressions); legacy High-IR LDS
//      writer, kLowLds/kLowBuf/kLowImg, Input::low_families, and XLAT_LOW deleted.
// v68: Native hardware 16-bit pixel interpolation, auto-probed F2I/Log2/minmax probes, unconditional Blackwell
//      FP lowering (native_pc_fp), whole-record scalar buffer bounds, half_form apart() vote reads, typed Low-IR
//      sinking, SM120 spv_live_range/PSB remat calibration, and equal early-exit image-bounds fusion.
// v70: Single-wave native Wave32 SubgroupConvergent promotion and synchronized-LDS ReadFirstLane uniformity.
// v71: Subgroup-scope convergence wrapper for early-return OpSelectionMerge enclosing OpGroupNonUniform* ops
//      (fixes SM120 NVVM Xid 109 WARPSYNC.ALL deadlock with zero extra MEMBAR/BAR), plus repeated-guard half-form
//      proof removing WorkgroupLockstep barriers on half-local 64-thread compute shaders.
// v72: include QuadBroadcast (365), QuadSwap (366), and Quad{All,Any}KHR (5110..5111) in subgroup early-return guard.
// v73: emit Subgroup OpControlBarrier before OpGroupNonUniform* in OpSelectionMerge merge blocks when the selection
//      condition repeats or a value-exchanging subgroup op runs (prevents SM120 NVVM CFG-merge / WARPSYNC Xid 109).
// v74: flatten diamond nested OpSelects in spv_gvn Step 8a2 (prevents SM120 NVVM miscompile under
//      VK_EXT_descriptor_heap + MemoryModelVulkan MakeVisible that corrupted #22923 CS_Prop_BatchCull LOD 2 u8[2].x).
// v75: narrow dead trailing lanes (and sweep zero-use) non-coherent Op::SBufferLoad in IR DCE so CBV UBO
//      declared_bytes, guards, and recipes reflect only live accessed bytes; generalize Step 8a2 OpSelect diamond
//      flattening to multi-level single-side and both-sides diamonds with known-condition specialization and boolean
//      predicate absorption/factoring (prevents remaining SM120 NVVM 617.42 miscompiles).
// v76: restrict spv_live_range_bools OpGroupNonUniformBroadcastFirst to strictly subgroup-uniform control flow
//      (no enclosing divergent branch and no preceding divergent OpReturn/Kill/Demote) and run post-GVN subgroup
//      exit-convergence OpMemoryBarrier guard after guard_subgroup_reconvergence (fixes SM120 WARPSYNC.ALL deadlock
//      in #23052 CS_PedStandardSkinning under buf_ssbo).
// v77: bit-exact u32 texel aliasing for R32*_FLOAT views (with 1.0f alpha preservation); MemoryModel::Vulkan
//      NonPrivateTexel / NonPrivatePointer & MakeAvailable|MakeVisible across compute/mesh/Wave64/WorkgroupAny/LDS
//      paths; full Uniform|Workgroup|Image semantics on retained mesh s_barrier; integer zero/denormal guard on
//      unproved FMulLegacy/FMadLegacy under fast_math=1/2 with explicit FPFastMathMode None.
// v78: collapse redundant Op::Select(c, tv, fv) in collapse_dead_lane_selects when tv and fv agree structurally on all
//      lanes satisfying an inner LaneSelect/Select predicate q and no !q lane observes the result (fixes SM120
//      miscompile of rerolled Site 11 store-index mux in #22923 CS_Prop_BatchCull).
// v79: narrow graphics stage Input/Output variables to exact live contiguous component runs (slot_map.h interface_runs,
//      shell_pixel/shell_mesh/shell_vertex, cutting SM120 mesh ISBE below the 16 KiB occupancy cliff) and prune dead
//      buffered mesh param words; extend known_bits (spv_mem_origin.cpp) to IMul24U/IMad24U/IMul24S/IMad24S/IAdd3/IBfi/
//      IBfeS/IAlignBit/IMinU/IMaxU/IMin3U/IMax3U plus D3D12 4-byte RootArg view_lo alignment (eliminating unaligned/
//      bounds-checked vertex-buffer fallbacks on Root SRVs); deduplicate compressed float pixel-export UnpackHalf2x16
//      and elide bit-exact pack_f16_rtz step-downs on exact-f16 constants/CvtF32F16 inputs.
// v80: emit Block + NonWritable PhysicalStorageBuffer structs (with alignment-aware vector splitting) for provably
//      read-only non-coherent buffer/global/scalar/BVH loads so SM120 NVuc emits LDG.E.CONSTANT instead of
//      LDG.E.STRONG.SM/LDG.E; promote non-PGO indexed StructuredBuffers (idxen, unknown oob_mode, bounded vector_end)
//      to direct buf_ssbo with DirectSsboBounds::indexed and requires_stride_align4; enable cbv_ubo and buf_ssbo
//      descriptor planning on outlined shaders.
// v81: prove legacy multiply checks and buffer alignment.
// v82: fold saturated legacy multiplies and share buffer loads.
// v83: Wave64 WorkgroupLockstep optimization bundle: in-loop half_local SESE EXEC-branch lifting (pass_exec_branch),
//      half_form(H) C_H/skip-guard retry for unpromoted wave ops in WorkgroupLockstep (wave_mode_compute),
//      lane_only_mask wave-wide MaskAny lowering via OpGroupNonUniformAny + wave_any_from_half_bool (spv_emit_core,
//      spv_wave, spv_wave_helpers, spv_wave_xchg), and dyadic FAdd/F16Add Wave64 DPP butterfly reduction lifting +
//      cross-half barrier batching (spv_wave_dpp, spv_wave_xchg).
// v84: Batch 4 shader-translator visual/soundness fixes: NaN->min3 5-op NMin(NMax) lowering for FMed3/F16Med3 (plus
//      2-const NClamp for F16Med3), [0, 1) upper clamp on FFract, turn range-reduction and tiny-input SFU guard on
//      FSin/FCos under native_pc_fp() (spv_float.cpp); Vulkan VUID-06348/06349 finite-direction and tmin >= 0 guards
//      at all four OpRayQueryInitializeKHR sites (spv_rayquery.cpp); reject unsound MaskAny(MaskFromLane(c)) unwrapping
//      when want_true == false in shell_mesh plan_direct_out (shell_mesh.cpp).
// v85: Track 7: replace set 2 binding 6 RtTlasTable linear search with O(1) PhysicalStorageBuffer64 load from
//      GPU-ordered per-TLAS native-address slot (spv_rayquery.cpp, pass_rayquery_emit*.cpp), and delete dead
//      RangeTable / range_lookup / split_span translator codegen.
inline constexpr uint32_t kVersion = 86;

enum class Reason : uint8_t {
    none,
    unknown_word,            // a reachable word with no row in the decoder's table
    past_end,                // control runs past the last word
    branch_into_instruction, // a branch target inside another instruction
    branch_out_of_range,     // a branch target outside the program
    unresolved_call,         // s_swappc to an address the walk cannot compute, other than the vertex fetch
    irreducible,             // a loop with two entries that node splitting could not reduce within the copy bound
    unsupported_operation,   // an operation with no lowering yet (isa/lower/*.tsv)
    unsupported_form,        // an operand form or modifier the lowering does not handle
    unsupported_construct,   // a lane construct of design section 3 that is refused
    bad_container,           // the container or one of its parts does not parse
    unsupported_stage,       // a stage this build does not translate yet
    count
};
const char* reason_name(Reason r);

struct Refusal {
    Reason reason = Reason::none;
    uint32_t offset = 0; // byte offset of the instruction in the program's code
    std::string text;    // the instruction in LLVM's syntax, when there is one
    std::string detail;  // what exactly is missing
};

enum class Stage : uint8_t { vertex, pixel, compute, mesh, export_vertex, geometry };

// One runtime-sized descriptor array of images (section 5.3): an image instruction's dimension, whether arrayed,
// the sampled type's numeric class, and sampled or storage. Index i is the same view in every array. An image
// descriptor names its view by index: word 0 the sampled view (every load whose slot kind is unknown, every sample),
// word 7 the storage view (stores, atomics, loads with glc or dlc or through a descriptor the program writes; zero
// for an SRV), word 6 the R64_UINT storage view of a 32_32_UINT UAV (64-bit atomics; zero otherwise).
struct ImageArray {
    uint8_t dim = 0; // the console's dim: field (0 1D .. 7 2D MSAA array)
    bool arrayed = false;
    uint8_t sampled_class = 0; // 0 float, 1 signed integer, 2 unsigned integer
    bool storage = false;
    uint32_t set = 0, binding = 0;
    bool operator==(const ImageArray&) const = default;
};

// A sampler the program builds from literal words (section 5.3): the layer finds or creates it and supplies its
// index (never 0) through the specialization constant `spec_id`.
struct LiteralSampler {
    uint32_t words[4] = {};
    uint32_t spec_id = 0;
    bool operator==(const LiteralSampler&) const = default;
};

// A signature element (ISG1 / OSG1): semantic, index, the console register it lives in, and the Vulkan location the
// translation gives it (derived from semantic and index through one fixed table, so stages link without a step).
struct Element {
    std::string semantic;
    uint32_t semantic_index = 0;
    uint32_t reg = 0;
    uint32_t mask = 0;          // components present (bit per x, y, z, w)
    uint8_t component_type = 0; // 1 uint32, 2 sint32, 3 float32 (as the signature encodes it)
    uint32_t location = 0;
    bool operator==(const Element&) const = default;
};

// A set of stage-interface words: user location L (0..31, the fixed table of emit/locations.cpp) component C (0..3)
// is bit 4L + C. A pixel program reports the words it loads (Description::input_words); a vertex or mesh program
// given that set (Input::live_outputs) writes no other user output word, since the linked pixel program reads none.
struct InterfaceWords {
    uint64_t bits[2] = {};
    static constexpr uint32_t kLocations = 32;
    void add(uint32_t location, uint32_t component) noexcept {
        const uint32_t b = 4 * location + (component & 3);
        if (location < kLocations)
            bits[b >> 6] |= 1ull << (b & 63);
    }
    bool has(uint32_t location, uint32_t component) const noexcept {
        const uint32_t b = 4 * location + (component & 3);
        return location < kLocations && (bits[b >> 6] >> (b & 63) & 1);
    }
    uint32_t location_mask(uint32_t location) const noexcept { // the four components' bits of one location
        return location < kLocations ? uint32_t(bits[location >> 4] >> (4 * (location & 15)) & 0xf) : 0;
    }
    bool contains(const InterfaceWords& o) const noexcept {
        return (o.bits[0] & ~bits[0]) == 0 && (o.bits[1] & ~bits[1]) == 0;
    }
    bool operator==(const InterfaceWords&) const = default;
};

// Static descriptor slot needing an R64_UINT storage image view for 64-bit image atomics (image_atomic_* dmask:0x3).
struct Atomic64Slot {
    uint32_t root_param = 0;
    uint32_t byte_offset = 0;
    bool dynamic = false;
    bool operator==(const Atomic64Slot&) const = default;
};

// Direct-root T# word-1 numeric format class specialization ABI (Stage 6C).
inline constexpr uint8_t kImageClassFloat = 1u << 0; // class 0: float / unorm / snorm / srgb / bc / other
inline constexpr uint8_t kImageClassSint = 1u << 1;  // class 1: signed integer
inline constexpr uint8_t kImageClassUint = 1u << 2;  // class 2: unsigned integer
inline constexpr uint8_t kImageClassAll = kImageClassFloat | kImageClassSint | kImageClassUint;
inline constexpr uint32_t kImageClassSpecRuleVersion = 1u;

// Access-kind flags for direct-root T# image slots in ImageClassSlotRecipe.
inline constexpr uint8_t kDirectImageSlotSampled = 1u << 0; // ImgSample (gather) or non-storage ImgLoad
inline constexpr uint8_t kDirectImageSlotStorage = 1u << 1; // ImgStore, ImgAtomic, or storage ImgLoad

// Immutable per-root-slot T# numeric format class fact supplied to `Input::root_image_classes`.
// `root_table` is the direct-root descriptor table ordinal (0..2); `byte_offset` is T# word 1's byte offset from that
// table's base (typically 32*slot + 4); `class_mask` is a non-empty subset of `kImageClassAll`; `root_dword`, when not
// `kAnyRootDword`, additionally requires the IR's unique root-argument dword origin to match.
struct RootImageClassFact {
    static constexpr uint16_t kAnyRootDword = 0xffffu;
    uint8_t root_table = 0;
    uint16_t byte_offset = 0;
    uint8_t class_mask = kImageClassAll;
    uint16_t root_dword = kAnyRootDword;
    constexpr bool operator==(const RootImageClassFact& o) const = default;
};

// Canonical slot dependency recipe published on `Description::image_class_slots` (sorted by root_table,
// word1_byte_offset). Only slots with `unique_origin == true` may be specialized; slots with ambiguous or dynamic
// root-dword origins are refused and kept generic (`applied_class_mask == kImageClassAll`).
struct ImageClassSlotRecipe {
    Stage stage = Stage::compute;
    uint8_t root_table = 0;
    uint8_t access_flags = 0;
    uint8_t applied_class_mask = kImageClassAll;
    uint16_t root_dword_origin = RootImageClassFact::kAnyRootDword;
    uint16_t word1_byte_offset = 0;
    uint16_t use_count = 0;
    uint16_t rule_version = uint16_t(kImageClassSpecRuleVersion);
    bool unique_origin = true;
    constexpr bool operator==(const ImageClassSlotRecipe& o) const = default;
};

// Direct-root V# buffer descriptor metadata specialization ABI (Stage 2A-1).
inline constexpr uint32_t kBufferMetaSpecRuleVersion = 1u;

// Bitmask of V# descriptor metadata fields consumed by a slot (`BufferMetaSlotRecipe::used_fields_mask`) or supplied /
// applied by a fact (`RootBufferMetaFact::field_mask` / `BufferMetaSlotRecipe::applied_fields_mask`).
inline constexpr uint8_t kBufMetaStride = 1u << 0;       // V# w1[29:16] (14-bit stride, 0..0x3fff)
inline constexpr uint8_t kBufMetaOobMode = 1u << 1;      // V# w3[29:28] (2-bit OOB_SELECT, 0..3)
inline constexpr uint8_t kBufMetaFormat = 1u << 2;       // V# w3[18:12] (7-bit BUF_FMT, 0..127)
inline constexpr uint8_t kBufMetaScalarExtent = 1u << 3; // u64(w2) * max(1u, stride) >= scalar_extent_min
inline constexpr uint8_t kBufMetaBaseAlign = 1u << 4;    // (w0 & (base_align - 1)) == 0 (base_align in {4, 8, 16})
inline constexpr uint8_t kBufMetaAll =
    kBufMetaStride | kBufMetaOobMode | kBufMetaFormat | kBufMetaScalarExtent | kBufMetaBaseAlign;

// Immutable per-root-slot V# buffer descriptor metadata fact supplied to `Input::root_buffer_meta`.
// `root_table` is the direct-root descriptor table ordinal (0..2); `byte_offset` is V# word 0's byte offset from that
// table's base (so w0=+0, w1=+4, w2=+8, w3=+12); `field_mask` is a non-empty subset of `kBufMetaAll`; `root_dword`,
// when not `kAnyRootDword`, additionally requires the IR's unique root-argument dword origin to match.
struct RootBufferMetaFact {
    static constexpr uint16_t kAnyRootDword = 0xffffu;
    uint8_t root_table = 0;
    uint8_t field_mask = 0;
    uint16_t byte_offset = 0;
    uint16_t root_dword = kAnyRootDword;
    uint16_t stride = 0;
    uint8_t oob_mode = 0;
    uint8_t format = 0;
    uint8_t base_align = 0;
    uint8_t reserved = 0;
    uint64_t scalar_extent_min = 0;
    constexpr bool operator==(const RootBufferMetaFact& o) const = default;
};

// Canonical direct-root V# buffer slot dependency recipe published on `Description::buffer_meta_slots` (sorted by
// root_table, byte_offset). Only slots with `unique_origin == true` may be specialized; slots with ambiguous or
// dynamic origins are flagged `unique_origin == false` and kept generic (`applied_fields_mask == 0`).
struct BufferMetaSlotRecipe {
    Stage stage = Stage::compute;
    uint8_t root_table = 0;
    uint8_t used_fields_mask = 0;
    uint8_t applied_fields_mask = 0;
    uint16_t root_dword_origin = RootBufferMetaFact::kAnyRootDword;
    uint16_t byte_offset = 0;
    uint16_t use_count = 0;
    uint16_t rule_version = uint16_t(kBufferMetaSpecRuleVersion);
    uint8_t required_base_align = 0;
    bool unique_origin = true;
    uint64_t max_scalar_end_byte = 0;
    constexpr bool operator==(const BufferMetaSlotRecipe& o) const = default;
};

// Direct-root T# image cube-array / descriptor-type metadata specialization ABI (Stage 2A-1; complements Stage 6C
// `RootImageClassFact` without breaking existing host callers).
inline constexpr uint32_t kImageMetaSpecRuleVersion = 1u;

inline constexpr uint8_t kImgMetaCubeArray = 1u << 0; // T# w4: (w4 & 0x1fff) > ((w4 >> 16) & 0x1fff) + 5 (unsigned)
inline constexpr uint8_t kImgMetaDescType = 1u << 1;  // T# w3[31:28]: 4-bit resource TYPE (0..15) for ImgGetResinfo
inline constexpr uint8_t kImgMetaAll = kImgMetaCubeArray | kImgMetaDescType;

// Immutable per-root-slot T# cube-array / descriptor-type metadata fact supplied to `Input::root_image_meta`.
// `byte_offset` is T# word 0's byte offset from `root_table`'s base (so w3=+12, w4=+16).
struct RootImageMetaFact {
    static constexpr uint16_t kAnyRootDword = 0xffffu;
    uint8_t root_table = 0;
    uint8_t field_mask = 0;
    uint16_t byte_offset = 0;
    uint16_t root_dword = kAnyRootDword;
    bool is_cube_array = false;
    uint8_t desc_type = 0;
    constexpr bool operator==(const RootImageMetaFact& o) const = default;
};

// Canonical direct-root T# cube/type slot dependency recipe published on `Description::image_meta_slots` (sorted by
// root_table, byte_offset).
struct ImageMetaSlotRecipe {
    Stage stage = Stage::compute;
    uint8_t root_table = 0;
    uint8_t used_fields_mask = 0;
    uint8_t applied_fields_mask = 0;
    uint16_t root_dword_origin = RootImageMetaFact::kAnyRootDword;
    uint16_t byte_offset = 0;
    uint16_t use_count = 0;
    uint16_t rule_version = uint16_t(kImageMetaSpecRuleVersion);
    bool applied_is_cube_array = false;
    uint8_t applied_desc_type = 0;
    bool unique_origin = true;
    constexpr bool operator==(const ImageMetaSlotRecipe& o) const = default;
};

// Guarded constant-buffer word specialization (profile-guided). A slot names one dword a direct-root V# reads with a
// uniform constant-offset scalar buffer load in the program's entry block: `root_table` (0..2) and `desc_byte_offset`
// (V# word 0's byte offset from that table's base, as RootBufferMetaFact::byte_offset) name the descriptor,
// `word_byte_offset` the dword's byte offset in the buffer. The buffer is the game's memory, CPU- or GPU-written,
// so a fact is only a guess: a translation given facts loads the words, and when every one equals its fact's `value`
// runs a copy of the program with them folded to constants (its dead branches removed), else the generic program.
// Both are exact for every buffer contents.
struct CbvWordFact {
    uint8_t root_table = 0;
    uint16_t desc_byte_offset = 0;
    uint32_t word_byte_offset = 0;
    uint32_t value = 0;
    constexpr bool operator==(const CbvWordFact& o) const = default;
};
// A word that decides some branch of the program (Description::cbv_word_slots, sorted by root_table, desc_byte_offset,
// word_byte_offset): what a profile observes to make CbvWordFacts. `branches`: conditional branches whose condition is
// a pure scalar function of such words and constants (folded away given facts); `applied`: a fact for it specialized
// this translation.
struct CbvWordSlot {
    uint8_t root_table = 0;
    uint16_t desc_byte_offset = 0;
    uint32_t word_byte_offset = 0;
    uint16_t branches = 0;
    bool applied = false;
    constexpr bool operator==(const CbvWordSlot& o) const = default;
};
inline constexpr uint32_t kMaxCbvWordFacts = 4; // words one guard tests (more facts: the four deciding the most
                                                // branches apply, the rest are ignored)

// Unconditional runtime ubershader constant / known-bits specialization ABI (Phase 2.2).
// Unlike guarded `CbvWordFact` (which duplicates the generic body inside one module behind an entry guard),
// `UserDataConstFact` and `CBufferConstFact` specialize the IR unconditionally so dead branches, dead descriptors,
// dead memory/image operations, and dead VGPR live ranges are eliminated completely. The host dispatches the
// specialized pipeline only when its verified witness matches, and falls back to the generic pipeline otherwise.
inline constexpr uint32_t kConstSpecRuleVersion = 1u;

// Known-bits specialization fact for a root-constant (UserData) dword in the parameter block P[0..param_dwords)
// (console user SGPR s[arg_base + root_dword]). Only applies to `ArgKind::constant` root dwords (never folds
// descriptor table, heap, or view pointers).
// Every bit i with `(known_mask >> i) & 1` is guaranteed equal to `(known_value >> i) & 1` at runtime.
// When `known_mask == ~0u`, the root constant folds directly to Op::Const32(known_value); partial masks propagate
// through bit-tests, shifts, masks, ranges, and signed/unsigned comparisons (e.g. single-bit feature flags).
struct UserDataConstFact {
    uint32_t root_dword = 0;  // index k in P[0..param_dwords) (console SGPR s[arg_base + root_dword])
    uint32_t known_mask = 0;  // 0 = no-op; ~0u = exact 32-bit constant
    uint32_t known_value = 0; // canonicalized with known_value &= known_mask
    constexpr bool operator==(const UserDataConstFact& o) const = default;
};

// Known-bits specialization fact for a direct-root read-only CBV / constant-buffer dword loaded via a uniform
// constant-offset non-glc/non-dlc `SBufferLoad` in ANY live block (not restricted to the entry block).
// `root_table` (0..2) and `desc_byte_offset` (V# word 0 byte offset from that table's base, 4-byte aligned) name the
// descriptor; `root_dword`, when not `kAnyRootDword`, additionally requires the IR's root-argument dword origin to
// match; `word_byte_offset` (4-byte aligned) names the dword inside the buffer.
struct CBufferConstFact {
    static constexpr uint16_t kAnyRootDword = 0xffffu;
    uint8_t root_table = 0;
    uint8_t reserved = 0;
    uint16_t desc_byte_offset = 0;
    uint16_t root_dword = kAnyRootDword;
    uint16_t reserved2 = 0;
    uint32_t word_byte_offset = 0;
    uint32_t known_mask = 0;  // 0 = no-op; ~0u = exact 32-bit constant
    uint32_t known_value = 0; // canonicalized with known_value &= known_mask
    constexpr bool operator==(const CBufferConstFact& o) const = default;
};

// Opt-in direct-root CBV -> Uniform Buffer (UBO -> hardware LDC/LDCU constant bank) binding fact.
// Names a direct-root read-only V# descriptor in table `root_table` (0..2) at `byte_offset` (and optional
// `root_dword`) that the host binds as a VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER at set 2, binding
// (kCbvUboBaseBinding + binding_slot) with byte extent <= kCbvUboMaxBytes (64 KiB) and 16-byte alignment.
struct CbvUboFact {
    static constexpr uint16_t kAnyRootDword = 0xffffu;
    uint8_t root_table = 0;
    uint8_t binding_slot = 0; // 0 .. kMaxCbvUboSlots-1 -> set 2 binding (11 + binding_slot)
    uint16_t byte_offset = 0;
    uint16_t root_dword = kAnyRootDword;
    uint16_t reserved = 0;
    uint32_t max_bytes = native_buf::kCbvUboMaxBytes; // declared Uniform array byte span (<= 65536)
    constexpr bool operator==(const CbvUboFact& o) const = default;
};

// Direct-root CBV UBO slot descriptor published on Description::cbv_ubo_slots when CBV UBO lowering is active.
struct CbvUboSlot {
    uint8_t root_table = 0;
    uint8_t binding_slot = 0; // set 2 binding = kCbvUboBaseBinding + binding_slot
    uint16_t byte_offset = 0;
    uint16_t root_dword_origin = CbvUboFact::kAnyRootDword;
    uint16_t use_count = 0;
    uint32_t declared_bytes = 0; // byte length of declared Uniform array (<= 65536)
    bool has_dynamic_offset = false;
    bool applied = false;
    constexpr bool operator==(const CbvUboSlot& o) const = default;
};

// Opt-in direct-root Buffer -> StorageBuffer (SSBO) binding fact.
// Names a direct-root V# descriptor in table `root_table` (0..2) at `byte_offset` (and optional `root_dword`) that
// the host binds as a VK_DESCRIPTOR_TYPE_STORAGE_BUFFER at set 2, binding (kBufSsboBaseBinding + binding_slot)
// following the 16B-aligned in-place binding contract in native_buffer_abi.h.
struct BufSsboFact {
    static constexpr uint16_t kAnyRootDword = 0xffffu;
    uint8_t root_table = 0;
    uint8_t binding_slot = 0; // 0 .. kMaxBufSsboSlots-1 -> set 2 binding (27 + binding_slot)
    uint16_t byte_offset = 0;
    uint16_t root_dword = kAnyRootDword;
    bool writable = false;
    bool stride_align4 = false; // host guarantees (stride & 3) == 0 -> branchless dword indexing
    constexpr bool operator==(const BufSsboFact& o) const = default;
};

// Direct-root Buffer SSBO slot descriptor published on Description::buf_ssbo_slots when direct SSBO lowering is active.
struct BufSsboSlot {
    uint8_t root_table = 0;
    uint8_t binding_slot = 0; // set 2 binding = kBufSsboBaseBinding + binding_slot
    uint16_t byte_offset = 0;
    uint16_t root_dword_origin = BufSsboFact::kAnyRootDword;
    uint16_t use_count = 0;
    bool writable = false;
    bool requires_stride_align4 = false; // true if shader relied on (stride & 3) == 0 (host must verify at bind time)
    bool applied = false;
    native_buf::DirectSsboBounds bounds;
    constexpr bool operator==(const BufSsboSlot& o) const = default;
};

enum Extension : uint32_t {
    ext_quad_control = 1u << 0,                  // VK_KHR_shader_quad_control
    ext_maximal_reconvergence = 1u << 1,         // VK_KHR_shader_maximal_reconvergence
    ext_barycentric = 1u << 2,                   // VK_KHR_fragment_shader_barycentric
    ext_mesh_shader = 1u << 3,                   // VK_EXT_mesh_shader
    ext_interlock = 1u << 4,                     // VK_EXT_fragment_shader_interlock (fragmentShaderPixelInterlock)
    ext_shader_fma = 1u << 5,                    // VK_KHR_shader_fma
    ext_subgroup_uniform_control_flow = 1u << 6, // VK_KHR_shader_subgroup_uniform_control_flow
    ext_image_int64_atomics = 1u << 7,           // VK_EXT_shader_image_atomic_int64 (shaderImageInt64Atomics)
    ext_ray_query = 1u << 8,                     // VK_KHR_ray_query + VK_KHR_acceleration_structure
    ext_ray_tracing_position_fetch = 1u << 9,    // VK_KHR_ray_tracing_position_fetch
    ext_compute_shader_derivatives = 1u << 11,   // VK_KHR_compute_shader_derivatives
};

enum Feature : uint32_t {
    feat_int64 = 1u << 0,
    feat_int16 = 1u << 1,
    feat_float16 = 1u << 2,
    feat_float64 = 1u << 3,
    feat_clip_distance = 1u << 4,
    feat_buffer_device_address = 1u << 5,
    feat_runtime_descriptor_array = 1u << 6,
    feat_int8 = 1u << 7,
    feat_storage_buffer_8bit = 1u << 8,
    feat_storage_buffer_16bit = 1u << 9,
    feat_robust_buffer_access2 = 1u << 10,
    feat_null_descriptor = 1u << 11,
    feat_storage_buffer_nonuniform = 1u << 12,
    feat_uniform_texel_dynamic = 1u << 13,
    feat_uniform_texel_nonuniform = 1u << 14,
    feat_storage_texel_dynamic = 1u << 15,
    feat_storage_texel_nonuniform = 1u << 16,
};

// How a program receives its root arguments (5.11).
enum class Launch : uint8_t {
    registers,  // the game's PRIV form: P[0..n) of the parameter block copied to the stage's user registers
    root_table, // the builder's form: P[0..1] the root table's 64-bit address (below 2^40), written by the layer
};

// What a translation hands back besides the words (section 5.10).
struct Description {
    Stage stage = Stage::compute;
    uint32_t root_signature_key = 0;  // flags | id << 16, the key it was translated for; the layer refuses a mismatch
    uint32_t param_dwords = 0;        // n: the dwords P[0..n) after res_base and smp_base in the parameter block
    uint32_t push_constant_bytes = 0; // 16 + 4n
    std::vector<ImageArray> images;
    std::vector<LiteralSampler> samplers;
    std::vector<Element> inputs, outputs;
    uint8_t clip_distances = 0, cull_distances = 0;
    // pixel: every user interface word the translation loads (by location and component; the linked vertex or mesh
    // stage's live outputs). Built-in inputs (position, front face, ...) are not in it.
    InterfaceWords input_words;
    bool point_size = false;
    uint32_t mesh_topology = 0, mesh_max_vertices = 0, mesh_max_primitives = 0;
    Launch launch = Launch::registers;
    bool reads_thread_counts = false;      // compute: the shell reads the dispatch block's thread counts (push 64..75)
    uint32_t console_group[3] = {1, 1, 1}; // compute: the console's group shape; group counts come from it (5.11)
    uint32_t workgroup[3] = {1, 1, 1};     // as declared (section 5.9: (N, 1, 1) for a whole-wave translation)
    // compute: host workgroups launched per console group along x (each runs one console wave; the program rebuilds
    // the console's group id and thread index from them): the layer multiplies its x group count by this
    uint32_t wave_groups = 1;
    bool full_subgroups = false;         // create with VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT
    uint32_t required_subgroup_size = 0; // 0: any
    uint32_t shared_bytes = 0;           // group-shared memory, exchange scratch included
    uint32_t extensions = 0;             // Extension bits
    uint32_t features = 0;               // Feature bits
    uint32_t vgprs = 0;                  // vector registers the program touches (highest + 1); for test shells
    // Input::mesh_split: the words of one group's record (both phases; 0 otherwise): 1 allocation word, 128 primitive
    // words, then 128 words per recorded output channel (struct-of-arrays by thread)
    uint32_t split_record_words = 0;
    std::vector<uint16_t> split_slots; // the recorded channels in record order: output target << 2 | channel
    // derivatives that may take a neighbour's launch leftover, at zero (lane_defined.cpp), and of them the exports
    // such a leftover reaches: where the rule can show on the screen
    uint32_t derivative_leftovers = 0, derivative_leftover_exports = 0;
    // wave-wide early-out votes (s_bcnt1 -> s_cbranch_scc0/1, dead count) lowered per 32-lane subgroup on 32-lane HW
    uint32_t subgroup_early_outs = 0;
    // vertex stage own-lane rule (wave_mode_vertex.cpp): bytecode offsets (bytes) of unproved first-lane/reduction
    // reads and packing-dependent votes lowered to the invocation's own value/bit (checked by
    // tests/vertex_neighbours.py)
    std::vector<uint32_t> own_lane_reads;
    std::vector<uint32_t> own_lane_votes;
    // 5.12: per uniform block (tables 0-2, the sampler heap), the bytes past the block's (P & 63) it is read for:
    // the largest constant offset plus the load's size; 0 when the block is not read
    uint32_t block_bytes[4] = {};
    // True iff every live memory access in this translation derives solely from descriptors, root tables, sampler heap,
    // or the program's own code table (no raw 64-bit pointer chasing, no global/BVH addresses).
    bool all_addresses_from_descriptors = false;
    bool has_global_store = false; // at least one global/flat store or global atomic (unbounded 64-bit address write)
    bool uses_ray_query = false;   // native RT: at least one Op::RayQuery traces a TLAS loaded through its slot
    bool has_sw_bvh_intersect = false;    // at least one live Op::BvhIntersect lowered via SW BVH (spv_bvh.cpp)
    bool has_sw_tlas_header_load = false; // at least one rewritten RT site kept a live guest TLAS+0x30 header load
    uint8_t sw_bvh_fallback_mask() const noexcept {
        return uint8_t((has_sw_bvh_intersect ? 1u : 0u) | (has_sw_tlas_header_load ? 2u : 0u));
    }
    // 64-bit image atomic descriptor slots requiring R64_UINT storage image views (populated by origin discovery).
    std::vector<Atomic64Slot> atomic64_slots;
    // Phase 2B direct-table buffer slots to stage into set 2 binding 10 (NativeBufferWitnessTable).
    std::vector<native_buf::DeclaredBufferSlot> declared_buffer_slots;
    // Stage 6C canonical direct-root T# slot dependency recipe for guarded profile-guided specialization.
    std::vector<ImageClassSlotRecipe> image_class_slots;
    // Stage 2A-1 canonical direct-root V# buffer and T# cube/type dependency recipes.
    std::vector<BufferMetaSlotRecipe> buffer_meta_slots;
    std::vector<ImageMetaSlotRecipe> image_meta_slots;
    // Entry-block constant-buffer words branch conditions depend on (guarded specialization candidates).
    std::vector<CbvWordSlot> cbv_word_slots;
    // Direct-root CBV slots promoted to Uniform Buffer bindings (set 2, bindings 11..26); empty when opt-in is OFF.
    std::vector<CbvUboSlot> cbv_ubo_slots;
    // Direct-root buffer slots promoted to StorageBuffer bindings (set 2, bindings 27..50); empty when opt-in is OFF.
    std::vector<BufSsboSlot> buf_ssbo_slots;
    // An override's `.desc` says `abi native-v1`: it reads the native binding ABI (host gfx/native_binding_abi.h, set
    // 3). Never set by translation, so it changes no emitted SPIR-V or translation description.
    bool native_abi = false;
    bool operator==(const Description&) const = default; // every field: translate_qsm_pair's identity checks
};

// What the target Vulkan device has enabled for shaders: facts the host probes once per device (it enables an
// extension only when its configuration asks for it). Each lets the translator choose an encoding or carry a proven
// fact into the module; none changes what a program computes, and all are off for the portable module (kVersion 60
// output byte-identical). A capability is part of Output::key.
struct TargetCaps {
    // Not a device capability but an encoding policy kept with them so it is part of the key: emit chained multi-exit
    // blocks as nested selections only, never as single-iteration OpLoopMerge break scopes (spv_emit_cfg.cpp pre-pass
    // B). That is the shape dxil-spirv emits; the break scopes were added for Blackwell (SM120) barrier pressure.
    bool no_flat_break_scopes = false;
    // No GVN Step 7a2 live-range kill fences (gvn_insert_state_kill_fences: OpPhi(..., OpUndef) before a value's
    // register is reused). The host sets it per program: a driver was reported to miscompile them in a few programs,
    // clobbering registers still live.
    bool no_state_kill_fences = false;
    // VK_NV_raw_access_chains: one vector OpRawAccessChainNV + OpLoad/OpStore for an aligned multi-dword buf_ssbo
    // access in place of a dword loop.
    bool raw_access_chains = false;
    // VK_KHR_shader_float_controls2: the module states its float rules itself (FPFastMathDefault, strict) and an
    // instruction carries its own FPFastMathMode (NotNaN|NotInf where a pass proved the result finite, AllowContract
    // where contraction is allowed) in place of NoContraction and SignedZeroInfNanPreserve.
    bool float_controls2 = false;
    // VK_KHR_shader_expect_assume: OpAssumeTrueKHR for a bound a pass proved (LDS, buffers).
    bool expect_assume = false;
    // VK_NV/EXT_shader_subgroup_partitioned: an active-subgroup key-match ballot (ballot(key ==
    // ReadFirstLane(key, exec))) as OpGroupNonUniformPartitionNV + BroadcastFirst.
    bool subgroup_partitioned = false;
    // VK_KHR_shader_untyped_pointers (+ workgroupMemoryExplicitLayout, 16-bit access): the Workgroup LDS as one
    // OpUntypedVariableKHR with u16 / u32 / uvec2 views, so a halfword store is a store and an aligned 8-byte access
    // one access.
    bool untyped_pointers = false;
    // VK_KHR_shader_subgroup_rotate (Vulkan 1.4): Dpp16 row_ror / quad-rotate and DsSwizzle quad-rotate as
    // OpGroupNonUniformRotateKHR.
    bool subgroup_rotate = false;
    // VK_KHR_shader_integer_dot_product (Vulkan 1.3): packed 4x8-bit byte-unpack dot product trees as OpSDot / OpUDot.
    bool integer_dot_product = false;
    // VK_KHR_zero_initialize_workgroup_memory (Vulkan 1.3): the whole Workgroup LDS starts as OpConstantNull in place
    // of a zeroing loop and its barrier.
    bool zero_init_workgroup_mem = false;
    // VK_KHR_compute_shader_derivatives (+ VK_KHR_shader_quad_control + VK_KHR_shader_maximal_reconvergence):
    // compute-stage implicit-LOD image samples and LOD queries emit DerivativeGroupLinearKHR + QuadDerivativesKHR +
    // MaximallyReconvergesKHR + OpImageSampleImplicitLod / OpImageQueryLod instead of emulated quad_grads
    // (OpGroupNonUniformQuadBroadcast + FSub + OpImageSampleExplicitLod Grad).
    bool compute_shader_derivatives = false;
    // VK_KHR_vulkan_memory_model (Vulkan 1.2 / SPIR-V 1.5+ core): emit OpMemoryModel Vulkan with per-access
    // MakePointerVisible/MakePointerAvailable | NonPrivatePointer and MakeTexelVisible/MakeTexelAvailable |
    // NonPrivateTexel (enabling wide coherent LDG.E.128/STG.E.128 and coherent storage images without legacy
    // Coherent/Volatile variable decorations).
    bool vulkan_memory_model = false;
    // Numeric NMin/NMax preserve the order of opposite-sign zeros and subnormals after signed flush-to-zero.
    bool minmax_orders_zero = false;
    bool operator==(const TargetCaps&) const = default;
};

// Non-owning sink for developer diagnostic traces (null by default: silent).
// Tools wire this to stderr when an XLAT_* trace switch is set (tools/env_options.h); runtime callers leave it null
// so libxlat never writes to stdio directly.
struct TraceSink {
    void (*write)(void* ctx, std::string_view text) = nullptr;
    void* ctx = nullptr;

    explicit operator bool() const noexcept { return write != nullptr; }
    void emit(std::string_view text) const {
        if (write && !text.empty())
            write(ctx, text);
    }
    bool operator==(const TraceSink&) const = default;
};

// Developer switches, off (or empty) by default. The library never reads the environment and never writes to stdio:
// the tools set these (tools/env_options.h maps the XLAT_* variables and attaches a stderr TraceSink) and the tests
// set them directly. Those marked (output) change the emitted module and are part of Output::key; the rest only emit
// diagnostics through `trace` (or files under `vertex_dump_dir`).
struct DebugOptions {
    std::string ir_passes;   // (output) explicit IR pass list (comma-separated; "none"); empty: the stage's default
    bool stage_rule = false; // (output) compute test shell: the stage's own pass list and wave-mode rule, the shell's
                             // register write-back dropped (gfx_whole compares what the stage itself writes)
    bool outline_shared = true; // (output) outlined functions share one state-machine body
    // (output) pass_outline's module size and net-savings gates; unset: its defaults (0 is a gate: every module, any
    // saving)
    std::optional<uint32_t> outline_min_insts, outline_min_savings;
    uint32_t outline_split_min_blocks = 0; // (output) 0: default monolithic-split gate; kNever: never split
    bool outline_exact_only = false;       // (output) no parametric outlining classes
    // (output) The module as its writers left it: the value numbering pass that runs over the finished SPIR-V is
    // skipped. That pass depends on the order it meets instructions in, so two modules that hold the same
    // instructions in another order may come out of it different; without it they are compared exactly (the
    // parity of a lowered module against its writer's, tools: XLAT_SPIRV_AS_WRITTEN=1). Never for a module that runs.
    bool spirv_as_written = false;
    // (output: a refusal) A lowered Low-dialect module is verified before it is written, and a
    // program whose lowered module does not verify is refused by what the verifier says (tools:
    // XLAT_VERIFY_LOWERED=1). The check of a lowering over many programs; a module that verifies is written the same.
    bool verify_lowered = false;
    // (output) Bit-exact oracle harnesses only: emit exact v_mul/mad_legacy_f32 (0 * Inf/NaN = 0, unfused mad) so
    // native compute/graphics differential oracles compare bit-for-bit against the RDNA2 interpreter.
    bool exact_mul_legacy = false;
    uint8_t outline_cold = 0; // (output) K=1 cold-region outlining: 0 off, 1 on, 2 audit only (log)
    std::optional<uint32_t> outline_cold_min_insts, outline_cold_min_region, outline_cold_max_boundary,
        outline_cold_max_regions, outline_cold_max_loop_depth; // (output) cold-region gates; unset: defaults
    bool outline_cold_any_arm = false;                         // (output) cold regions need not be a branch arm
    bool outline_log = false;                                  // outlining decisions (trace)
    bool rayquery_log = false;                                 // native ray-query matching decisions (trace)
    bool reroll_log = false;                                   // loop rerolling decisions (trace)
    uint8_t fold_stats = 0;        // pass_fold counts (trace): 1 the fold kinds, 2 also the live operations by name
    bool lane_pair_census = false; // mesh: what each active lane pair buys (trace)
    bool mesh_form = false;        // mesh: each program's wave form (trace)
    bool vertex_own_lane = false;  // vertex: the own-lane reads a wave of one takes (trace)
    std::string vertex_dump_dir;   // vertex: <dir>/<program_id>.ir, the IR and the one-lane form's findings
    TraceSink trace;               // diagnostic output sink for the trace switches above (null: silent)
    static constexpr uint32_t kNever = 0xffffffffu;
    bool operator==(const DebugOptions&) const = default;
    // A content hash of the (output) switches (0 when all are at their defaults), for Output::key.
    uint64_t output_hash() const noexcept;
};

struct Input {
    std::span<const uint8_t> container; // the DXBC container as pipeline creation receives it
    uint32_t payload = 0;               // FSSM payload: 1 selects the plain-vertex form of a two-payload container
    std::string_view name;              // the program's name, for refusals only
    bool compute_shell = false;         // tests: the program body in the compute test shell (below), with its
                                        // stage's launch layout (root arguments with their kinds, system values)
    bool table_blocks = true;  // 5.12: scalar loads at constant offsets through the first three table arguments and
                               // the sampler-heap dword read the uniform blocks; false emits plain loads (the
                               // differential check). The compute shell always loads.
    // Split geometry (GFX_SPLIT_GEOMETRY, perf-frametime): 1 = phase 1, the mesh program's body as a batched compute
    // shader (the batched-compute ABI: per-draw root arguments from inst_table, groups from wg_map) that stores each
    // group's allocation word, primitive words and the live output channels to a record at push byte 32; 2 = phase 2,
    // a copy-mesh with the mesh shell's own output epilogue fed from that record (push bytes 64: this draw's
    // InstanceRecord address; the records' base at its +104). 0 = off (the default).
    // 4 (gate 67, 5B): as 2, its push words at 152/160 (a native-v1 pipeline's direct bases), no table blocks;
    // 5: the complement of 2/4: a group with a record outputs nothing, one without runs the program's body (as 3)
    uint8_t mesh_split = 0;
    bool mesh_capture = false; // tests: the mesh shell also stores what it outputs (stage_mesh.cpp, kMeshCapture*) at
                               // the address in specialization constants 1000 (low) and 1001 (high)
    bool device_flushes_denormals = false;   // section 6: true when the target Vulkan device was measured to flush f32
                                             // denormals to zero on input and output; false emits the portable flush.
    bool device_contracts_const_mul = false; // measured: the device's compiler fuses a multiply by a power-of-two
                                             // constant with an add in spite of NoContraction (RADV); RDNA1's
                                             // v_mad/v_mac then take the edges of the rounded product from its bits
    bool device_f2i_saturates = false;       // measured: OpConvertFToU / OpConvertFToS saturate out-of-range inputs and
                                             // map NaN -> 0 bit-for-bit like RDNA2 v_cvt_u32_f32 / v_cvt_i32_f32
    bool device_log2_edges_exact = false;    // measured: GLSL Log2 returns -inf on +/-0/+/-denorm, NaN on <0/NaN, +inf
                                             // on +inf (RTX 5080 MUFU.LG2)
    bool device_pack_half_rtz = false;       // measured: GLSL PackHalf2x16 rounds toward zero (RADV: v_cvt_pkrtz);
                                             // never taken for round to nearest there, and a toward-zero pack needs
                                             // no step after it
    bool device_shift_add_carry_wrong = false; // measured: a scalar add's carry counts the bits its shifted operand
                                               // dropped (ACO's s_lshlN_add_u32 fold, Mesa 26.3.2): the carries and
                                               // 64-bit adds with such an operand are rewritten (spv_carry_guard.h)
    bool device_fma = false;     // the target device has VK_KHR_shader_fma (shaderFmaFloat32, plus shaderFmaFloat16
                                 // when device_float16 is enabled): a fused multiply-add is OpFmaKHR, rounded once;
                                 // false keeps GLSL Fma (RADV's rounds twice)
    bool device_float16 = false; // the target device has shaderFloat16 and shaderInt16: f32_to_f16_rne uses OpFConvert
                                 // %half; false emits the portable integer RNE form with no 16-bit capabilities
    bool device_float16_szinp = false; // the target device satisfies supports_native_float16_arith() (shaderFloat16,
                                       // shaderInt16, and VkPhysicalDeviceVulkan12Properties::
                                       // shaderSignedZeroInfNanPreserveFloat16; Vulkan VUID 06293): native %half /
                                       // %v2half arithmetic may emit OpExecutionMode SignedZeroInfNanPreserve 16; false
                                       // falls back to the portable f32 lowering
    bool device_quad_divergent_implicit_lod = false; // VkPhysicalDeviceDescriptorIndexingProperties::
                                                     // quadDivergentImplicitLod: true keeps native implicit LOD on
                                                     // intra-quad divergent pixel descriptors (NVIDIA); false emits
                                                     // explicit quad gradients (RADV, llvmpipe)
    bool device_storage_8_16bit = false; // the target device has shaderInt8, shaderInt16, storageBuffer8BitAccess, and
                                         // storageBuffer16BitAccess: 8- and 16-bit PSB stores emit native Aligned 1/2
                                         // OpStore instead of 32-bit compare-exchange loops
    bool loop_guard = false; // tests: trip counter on every emitted loop; marks the 16-byte buffer at spec constants
                             // 1002 (low) and 1003 (high) with {1, pc, wg_x, lane} and exits if exceeded
    bool loop_guard_faults = false; // the game's form (when loop_guard is off): past kLoopGuardLimit trips the
                                    // invocation writes a loop-trip record (the loop's byte offset, program_id) into
                                    // the range table's fault ring (design 5.13; host/gfx/range_table.h) and returns,
                                    // storing and exporting nothing more (a pixel invocation is demoted first)
    uint32_t program_id = 0;        // the id that record carries (the provider's), and an address fault's (5.13)
    bool unwritten_sampler_faults = false; // diagnosis: a sample through a sampler loaded from memory whose host index
                                           // (word 3 bits 11:0) is 0, a sampler descriptor the host never wrote,
                                           // writes a record (the instruction's byte offset, program_id) into the
                                           // fault ring as a loop trip does (kFaultUnwrittenSampler); off by default
                                           // for its compare and branch on every such sample
    bool lookup_all_addresses = false;     // legacy no-op compat field (RangeTable lookup codegen deleted in v85)
    bool exact_intersection = false;       // tests: image_bvh* in the console unit's own bits (binary32 toward zero, in
                                           // integers), the reference the native form is proven against
    // (tests/intersect_native.py); else the device's floats, the box test widened
    // two ulps outward
    bool direct_addresses = false; // tests: no address is looked up (5.13 off), as before it: the lookup's cost
    bool count_lookups = false; // tests: each lookup adds one to the fault buffer header's reserved word (+8), so the
                                // lookups a dispatch makes can be counted (the lookup's cost; local lookup-cost.md)
    uint32_t subgroup_size = 0; // compute convergent form: required subgroup size (0 = default 32, or 64 for wave64)
    uint32_t mesh_preferred_workgroup =
        0; // VkPhysicalDeviceMeshShaderPropertiesEXT::maxPreferredMeshWorkGroupInvocations (0 = 128)
    bool native_ray_query = false; // replace proven bvh64 traversal regions with SPV_KHR_ray_query
    bool device_ray_tracing_position_fetch =
        true; // VK_KHR_ray_tracing_position_fetch (rayTracingPositionFetch) is enabled alongside ray_query
    // With native_ray_query: replace order-dependent backface/frontface min_t leak-plug sites with the canonical
    // order-independent two-query hardware traversal (Checkpoint D; false keeps the guest traversal at those sites).
    bool native_ray_query_canonical_leak_plug = true;
    // Opt-in switch (OFF by default; tools: XLAT_REUSE_RAY_QUERY=1): pool/coalesce all non-overlapping RayQueryKHR
    // Function variables (including 2..8-slot shaders and Op::RayQuery helpers) into minimal reused objects.
    bool reuse_ray_query = false;
    bool dual_src_blend = false;   // pixel: target 0 blends with a second source; mrt1 is Location 0 Index 1
    bool quad_sample_mask = false; // pixel: apply 64-bit 2x2 quad sample mask from push offset 144 (OMSetSampleMaskX)
    uint8_t full_precision_rt_mask =
        0; // pixel: bit i = 1 when target i is 32-bit float or 16-bit UNORM/SNORM (keep f32 export precision)
    // vertex (plain, no geometry stage) and mesh: write only the user output words in live_outputs, the linked pixel
    // program's Description::input_words (none without a pixel program). Position and clip/cull distances are kept.
    // false: every output is written (the generic translation, linkable with any pixel program).
    bool prune_outputs = false;
    InterfaceWords live_outputs;
    native_buf::NativeBufferCaps
        native_buffer_caps; // Phase 2B native buffer descriptor heap capabilities (off when default)
    // Stage 6C opt-in immutable direct-root T# numeric-class specialization facts (empty = generic translation).
    std::span<const RootImageClassFact> root_image_classes;
    // Stage 2A-1 opt-in immutable direct-root V# buffer and T# cube/type specialization facts (empty = generic).
    std::span<const RootBufferMetaFact> root_buffer_meta;
    std::span<const RootImageMetaFact> root_image_meta;
    // Opt-in guarded constant-buffer word specialization facts (empty = generic translation; see CbvWordFact).
    std::span<const CbvWordFact> cbv_words;
    // Opt-in unconditional root-constant (UserData) and direct-root CBV known-bits specialization facts (Phase 2.2;
    // empty = generic translation, 100% byte-identical output and content key).
    std::span<const UserDataConstFact> user_data_consts;
    std::span<const CBufferConstFact> cbuffer_consts;
    // Opt-in direct-root CBV -> Uniform Buffer (LDC/LDCU constant bank) lowering (OFF by default; tools:
    // XLAT_CBV_UBO=1).
    bool auto_cbv_ubo = false;
    std::span<const CbvUboFact> cbv_ubo_slots;
    // Opt-in direct-root Buffer -> StorageBuffer (SSBO) lowering (OFF by default; tools: XLAT_BUF_SSBO=1).
    bool auto_buf_ssbo = false;
    std::span<const BufSsboFact> buf_ssbo_slots;
    // Opt-in native IEEE-754 f16<->f32 conversions without NaN-payload preservation wrappers (OFF by default; tools:
    // XLAT_FAST_F16_CVT=1). Bit-exact for all finite/zero/denormal/Inf values; returns a valid quiet NaN for NaN.
    bool fast_f16_cvt = false;
    // Opt-in native FTZ f32 arithmetic lowerings without software -0/+0 tie or unfused FMad wrappers (OFF by default;
    // tools: XLAT_FAST_FP_FTZ=1). Active only when device_flushes_denormals is true; lowers FMin/FMax/FMin3/FMax3/
    // FClamp01/FClampOrd (and f16-via-f32 min/max/clamp ops) to direct GLSL NMin/NMax (enabling .SAT fusion), FMed3
    // to 2-op NMin(NMax(x, lo), hi) for two finite constants (NaN -> lo) or 4-op NMax(lo, NMin(hi, c)) for general
    // dynamic args (HLSL-style NaN suppression without OpIsNan), FOutMod to plain OpFMul, and FMad to single-rounded
    // OpFmaKHR when device_fma. Keeps exact FFloor/FCeil subnormal guards and FLog2 pow2 table intact.
    bool fast_fp_ftz = false;
    // Unbarriered same-PSO compute dispatch instancing variant. The runtime selects it for eligible batches.
    // Compute stage with Launch::registers only: push bytes 16..31 carry {u64 inst_table_bda, u64 wg_map_bda},
    // WorkgroupId.x indexes wg_map[w] -> {u16 inst_idx, u16 wg_x, u16 wg_y, u16 wg_z}, and root args load from
    // inst_table[inst_idx].args[0..11] (128 B/instance) with table_blocks disabled so per-instance descriptor tables
    // load via BDA without sharing set-2 uniform blocks.
    bool batched_compute_dispatch = false;
    // Opt-in (OFF by default; tools: XLAT_ALIGNED_WIDE_LOADS=1): a multi-dword load through a device address states
    // the alignment its address is proven to have (from constants, known bits, and RootBufferMetaFact::base_align),
    // where it otherwise states 4. Measured on the RTX 5080 (xlat_vk probe-spv): NVuc reads four dwords in one 128-bit
    // load only from a load that says Aligned 16, and two in one 64-bit load only at Aligned 8; at Aligned 4 it reads
    // dword by dword whatever the vector type (292 us against 95 us and 144 us for the same bytes). Four dwords proven
    // 8-aligned are read as two pairs.
    bool aligned_wide_loads = false;
    // What the target device has enabled for shaders (TargetCaps above; all off: the portable module).
    TargetCaps caps;
    // Opt-in wide fast-math mode (OFF by default; tools: XLAT_FAST_MATH=1|2):
    //   - 0 (default): strict Xbox bit-exact FP semantics.
    //   - 1 (wide, depth-invariance-safe): unifies fast_f16_cvt, fast_fp_ftz, and fast_fp_contraction on Compute &
    //     non-FragDepth Pixel (preserving Z-prepass invariance), drops SignedZeroInfNanPreserve / sets
    //     FPFastMathDefault, and relaxes remaining strict FP wrappers.
    //   - 2 (ultra-wide everywhere, experimental): everything in 1, plus contraction/reassoc/fused FMad on all stages.
    uint8_t fast_math = 0;
    DebugOptions debug; // developer switches (above); default: none
};

// Loop trip-counter bound when Input::loop_guard is true (total loop iterations per invocation).
inline constexpr uint32_t kLoopGuardLimit = 1u << 20;

// The compute test shell (design section 6, tests 2 and 3). One invocation is one lane of a case; workgroups of 64,
// or of one case (`lanes` must then be the wave) when the program uses the local data share.
// Push constants (48 bytes): u64 res_base, u64 smp_base, u64 in, u64 out, u32 nv, u32 lanes, u32 count, u32 tail.
// `in` holds `count` case records of 130 + nv * lanes + tail words: s0..s127 by operand number (vcc 106/107, m0 124,
// exec 126/127), SCC at 128, word 129 unused, then v[r] of lane l at 130 + r * lanes + l, then the tail: the local
// data share's first `tail` words (384 or more), which hold the interpolation parameters in the hardware's layout
// (attribute a, channel c: P0 at 12a + 2c, P10 at 12a + 2c + 1, P20 at 12a + 8 + c). A program that uses the share
// gets one of kShellLdsWords words a case, loaded from the tail (zero past it) and written back to it at the end.
// `out` holds count * lanes records of 130 + nv + 230 words: s0..s127 (those the program touches), SCC
// at 128, the exec bit at 129, v0..v(nv-1) at 130, then 46 export slots of five words (mrt0..7, pos0..3,
// param0..31, mrtz, null): four values (16-bit halves unpacked to one each under compr) and en | compr << 4 |
// done << 5 | vm << 6; `null` writes its flags word only.
// Words the program does not write are left as the caller filled them. Exec of lane l is bit l of exec.
inline constexpr uint32_t kShellInWords = 130 + 384, kShellOutWords = 130 + 230; // plus nv * lanes, plus nv
inline constexpr uint32_t kShellLdsWords = 4096; // 16 KiB: the hardware oracle's tests allocate as much

struct Output {
    std::vector<uint32_t> spirv; // empty when refused
    Description desc;
    Refusal refusal;           // reason none when translated
    uint64_t key[2] = {};      // content key: container bytes, payload, kVersion
    uint32_t instructions = 0; // reachable instructions
};

// Shared capability rule for native %half / %v2half arithmetic: Vulkan VUID 06293 requires
// VkPhysicalDeviceVulkan12Properties::shaderSignedZeroInfNanPreserveFloat16 for OpExecutionMode
// SignedZeroInfNanPreserve 16 alongside shaderFloat16 and shaderInt16. Production device setup and the Vulkan test
// harness both select native half arithmetic through this rule.
inline constexpr bool supports_native_float16_arith(bool shader_float16, bool shader_int16,
                                                    bool shader_szinp_float16) noexcept {
    return shader_float16 && shader_int16 && shader_szinp_float16;
}

// Verify every direct-root CBV UBO (set 2, bindings 11..26) and direct-root SSBO (set 2, bindings 27..50)
// declared in a SPIR-V module has a matching slot recipe in `desc`. Used by both the offline replay runner
// (`vk_compute.cpp`) and the live override loader (`translation.cpp`) so an override using direct bindings
// is never attached to a non-PGO fallback variant or a description missing those slots.
inline bool direct_buffer_bindings_present(std::span<const uint32_t> words, const Description& desc) {
    using namespace native_buf;
    if (words.size() < 5 || words[0] != 0x07230203u)
        return false;
    struct VarBind {
        uint32_t id = 0;
        uint32_t set = ~0u;
        uint32_t index = ~0u;
    };
    std::vector<VarBind> vars;
    auto slot_of = [&](uint32_t id) -> VarBind& {
        for (auto& v : vars) {
            if (v.id == id)
                return v;
        }
        vars.push_back({id, ~0u, ~0u});
        return vars.back();
    };
    for (size_t i = 5; i < words.size();) {
        const uint32_t wc = words[i] >> 16;
        const uint32_t op = words[i] & 0xffffu;
        if (!wc || wc > words.size() - i)
            return false;
        if (op == 54u) // OpFunction
            break;
        if (op == 71u && wc == 4u) { // OpDecorate
            if (words[i + 2] == 33u) // Decoration::Binding
                slot_of(words[i + 1]).index = words[i + 3];
            else if (words[i + 2] == 34u) // Decoration::DescriptorSet
                slot_of(words[i + 1]).set = words[i + 3];
        }
        i += wc;
    }
    for (const auto& v : vars) {
        if (v.set != kNativeBufferSet)
            continue;
        auto has_slot = [](uint32_t slot, const auto& list) {
            for (const auto& s : list) {
                if (s.binding_slot == slot)
                    return true;
            }
            return false;
        };
        if (v.index >= kCbvUboBaseBinding && v.index - kCbvUboBaseBinding < kMaxCbvUboSlots &&
            !has_slot(v.index - kCbvUboBaseBinding, desc.cbv_ubo_slots))
            return false;
        if (v.index >= kBufSsboBaseBinding && v.index - kBufSsboBaseBinding < kMaxBufSsboSlots &&
            !has_slot(v.index - kBufSsboBaseBinding, desc.buf_ssbo_slots))
            return false;
    }
    return true;
}

// Parse the recipe subset (`key`, `wave_groups`, `sampler`, `cbv_ubo`, `buf_ssbo`, `abi`) of an `xlat` `.desc` sidecar
// into `D` (`wave_groups` 1 when absent; a count outside 1..64 is refused; `abi` takes only `native-v1`). Used by the
// live override loader
// (`translation.cpp`) to verify exact binding & sampler recipe parity and to describe a replaced program without its
// translation (inspect_override_container).
inline bool parse_override_desc_recipes(std::string_view text, Description& D) {
    D = Description{};
    bool any = false;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t eol = text.find('\n', pos);
        if (eol == std::string_view::npos)
            eol = text.size();
        std::string_view line = text.substr(pos, eol - pos);
        pos = eol + 1;
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t'))
            line.remove_suffix(1);
        if (line.empty() || line[0] == '#')
            continue;
        std::string s(line);
        if (line.rfind("key ", 0) == 0) {
            unsigned rkey = 0;
            if (std::sscanf(s.c_str(), "key %x", &rkey) != 1)
                return false;
            D.root_signature_key = rkey;
            any = true;
        } else if (line.rfind("abi ", 0) == 0) {
            if (line.substr(4) != "native-v1")
                return false;
            D.native_abi = true;
            any = true;
        } else if (line.rfind("wave_groups ", 0) == 0) {
            unsigned groups = 0;
            if (std::sscanf(s.c_str(), "wave_groups %u", &groups) != 1 || groups < 1u || groups > 64u)
                return false;
            D.wave_groups = groups;
        } else if (line.rfind("sampler ", 0) == 0) {
            LiteralSampler smp{};
            if (std::sscanf(s.c_str(), "sampler %u %x %x %x %x", &smp.spec_id, &smp.words[0], &smp.words[1],
                            &smp.words[2], &smp.words[3]) != 5)
                return false;
            D.samplers.push_back(smp);
            any = true;
        } else if (line.rfind("cbv_ubo ", 0) == 0) {
            unsigned table = 0, binding = 0, offset = 0, origin = 0, uses = 0, decl_bytes = 0;
            int dyn = 0, applied = 0;
            if (std::sscanf(s.c_str(), "cbv_ubo %u %u %u %u %u %u %d %d", &table, &binding, &offset, &origin, &uses,
                            &decl_bytes, &dyn, &applied) != 8 ||
                table >= 3u || binding >= native_buf::kMaxCbvUboSlots || decl_bytes > native_buf::kCbvUboMaxBytes)
                return false;
            CbvUboSlot slot{uint8_t(table), uint8_t(binding), uint16_t(offset), uint16_t(origin), uint16_t(uses)};
            slot.declared_bytes = decl_bytes;
            slot.has_dynamic_offset = dyn != 0;
            slot.applied = applied != 0;
            D.cbv_ubo_slots.push_back(slot);
            any = true;
        } else if (line.rfind("buf_ssbo ", 0) == 0) {
            unsigned table = 0, binding = 0, offset = 0, origin = 0, uses = 0;
            int writable = 0, align4 = 0, applied = 0;
            unsigned vec_end = native_buf::DirectSsboBounds::kUnbounded;
            int scalar = 1, indexed = 0;
            const int n = std::sscanf(s.c_str(), "buf_ssbo %u %u %u %u %u %d %d %d vector_end=%u scalar=%d indexed=%d",
                                      &table, &binding, &offset, &origin, &uses, &writable, &align4, &applied, &vec_end,
                                      &scalar, &indexed);
            if ((n != 8 && n != 10 && n != 11) || table >= 3u || binding >= native_buf::kMaxBufSsboSlots ||
                vec_end > native_buf::DirectSsboBounds::kUnbounded)
                return false;
            BufSsboSlot slot{uint8_t(table), uint8_t(binding), uint16_t(offset), uint16_t(origin), uint16_t(uses)};
            slot.writable = writable != 0;
            slot.requires_stride_align4 = align4 != 0;
            slot.applied = applied != 0;
            if (n >= 10) {
                slot.bounds.vector_end = uint16_t(vec_end);
                slot.bounds.scalar_reads = scalar != 0;
                slot.bounds.indexed = (n == 11) ? (indexed != 0) : false;
            }
            D.buf_ssbo_slots.push_back(slot);
            any = true;
        }
    }
    return any;
}

// True when a SPIR-V override declares any direct-root CBV/SSBO binding (set 2, 11..50) or SpecId constant,
// meaning live substitution must verify exact binding & sampler recipes against a matching `.desc` sidecar.
inline bool override_needs_recipe_sidecar(std::span<const uint32_t> words) {
    using namespace native_buf;
    if (words.size() < 5 || words[0] != 0x07230203u)
        return true;
    struct VarBind {
        uint32_t id = 0;
        uint32_t set = ~0u;
        uint32_t index = ~0u;
    };
    std::vector<VarBind> vars;
    auto slot_of = [&](uint32_t id) -> VarBind& {
        for (auto& v : vars) {
            if (v.id == id)
                return v;
        }
        vars.push_back({id, ~0u, ~0u});
        return vars.back();
    };
    for (size_t i = 5; i < words.size();) {
        const uint32_t wc = words[i] >> 16;
        const uint32_t op = words[i] & 0xffffu;
        if (!wc || wc > words.size() - i)
            return true;
        if (op == 54u) // OpFunction
            break;
        if (op == 71u && wc == 4u) { // OpDecorate
            if (words[i + 2] == 1u)  // Decoration::SpecId
                return true;
            if (words[i + 2] == 33u) // Decoration::Binding
                slot_of(words[i + 1]).index = words[i + 3];
            else if (words[i + 2] == 34u) // Decoration::DescriptorSet
                slot_of(words[i + 1]).set = words[i + 3];
        }
        i += wc;
    }
    for (const auto& v : vars) {
        if (v.set != kNativeBufferSet)
            continue;
        if ((v.index >= kCbvUboBaseBinding && v.index - kCbvUboBaseBinding < kMaxCbvUboSlots) ||
            (v.index >= kBufSsboBaseBinding && v.index - kBufSsboBaseBinding < kMaxBufSsboSlots))
            return true;
    }
    return false;
}

// Verify every direct CBV/SSBO binding and literal-sampler SpecId declared by an override SPIR-V matches
// identical applied guest descriptor recipes between the override's expected `.desc` and the live variant's `desc`.
inline bool override_recipes_match(std::span<const uint32_t> words, const Description& expected,
                                   const Description& live) {
    using namespace native_buf;
    if (words.size() < 5 || words[0] != 0x07230203u)
        return false;
    struct VarBind {
        uint32_t id = 0;
        uint32_t set = ~0u;
        uint32_t index = ~0u;
        bool is_group = false;
    };
    struct GroupDec {
        uint32_t group = 0;
        uint32_t target = 0;
    };
    std::vector<VarBind> vars;
    std::vector<GroupDec> group_decs;
    std::vector<uint32_t> spec_ids;
    auto slot_of = [&](uint32_t id) -> VarBind& {
        for (auto& v : vars) {
            if (v.id == id)
                return v;
        }
        vars.push_back({id, ~0u, ~0u, false});
        return vars.back();
    };
    for (size_t i = 5; i < words.size();) {
        const uint32_t wc = words[i] >> 16;
        const uint32_t op = words[i] & 0xffffu;
        if (!wc || wc > words.size() - i)
            return false;
        if (op == 54u) // OpFunction
            break;
        if (op == 71u && wc == 4u) { // OpDecorate
            if (words[i + 2] == 1u)  // Decoration::SpecId
                spec_ids.push_back(words[i + 3]);
            else if (words[i + 2] == 33u) // Decoration::Binding
                slot_of(words[i + 1]).index = words[i + 3];
            else if (words[i + 2] == 34u) // Decoration::DescriptorSet
                slot_of(words[i + 1]).set = words[i + 3];
        }
        i += wc;
    }
    for (uint32_t sid : spec_ids) {
        const LiteralSampler* exp_s = nullptr;
        for (const auto& s : expected.samplers) {
            if (s.spec_id == sid) {
                exp_s = &s;
                break;
            }
        }
        const LiteralSampler* live_s = nullptr;
        for (const auto& s : live.samplers) {
            if (s.spec_id == sid) {
                live_s = &s;
                break;
            }
        }
        // Reject if either the expected sidecar or live variant lacks a recipe for a SpecId used as a sampler,
        // or if their sampler words disagree.
        if ((exp_s || live_s) &&
            (!exp_s || !live_s || std::memcmp(live_s->words, exp_s->words, sizeof(live_s->words)) != 0))
            return false;
    }
    for (const auto& v : vars) {
        if (v.set != kNativeBufferSet)
            continue;
        if (v.index >= kCbvUboBaseBinding && v.index - kCbvUboBaseBinding < kMaxCbvUboSlots) {
            const uint32_t slot = v.index - kCbvUboBaseBinding;
            const CbvUboSlot* exp_c = nullptr;
            const CbvUboSlot* live_c = nullptr;
            for (const auto& c : expected.cbv_ubo_slots)
                if (c.binding_slot == slot && c.applied)
                    exp_c = &c;
            for (const auto& c : live.cbv_ubo_slots)
                if (c.binding_slot == slot && c.applied)
                    live_c = &c;
            if (!exp_c || !live_c)
                return false;
            if (live_c->root_table != exp_c->root_table || live_c->byte_offset != exp_c->byte_offset ||
                live_c->root_dword_origin != exp_c->root_dword_origin ||
                live_c->declared_bytes < exp_c->declared_bytes ||
                live_c->has_dynamic_offset != exp_c->has_dynamic_offset)
                return false;
        } else if (v.index >= kBufSsboBaseBinding && v.index - kBufSsboBaseBinding < kMaxBufSsboSlots) {
            const uint32_t slot = v.index - kBufSsboBaseBinding;
            const BufSsboSlot* exp_b = nullptr;
            const BufSsboSlot* live_b = nullptr;
            for (const auto& b : expected.buf_ssbo_slots)
                if (b.binding_slot == slot && b.applied)
                    exp_b = &b;
            for (const auto& b : live.buf_ssbo_slots)
                if (b.binding_slot == slot && b.applied)
                    live_b = &b;
            if (!exp_b || !live_b)
                return false;
            if (live_b->root_table != exp_b->root_table || live_b->byte_offset != exp_b->byte_offset ||
                live_b->root_dword_origin != exp_b->root_dword_origin || (exp_b->writable && !live_b->writable) ||
                live_b->requires_stride_align4 != exp_b->requires_stride_align4 ||
                live_b->bounds.vector_end < exp_b->bounds.vector_end ||
                (exp_b->bounds.scalar_reads && !live_b->bounds.scalar_reads) ||
                (exp_b->bounds.indexed && !live_b->bounds.indexed))
                return false;
        }
    }
    return true;
}

// Resolve the exact direct CBV/SSBO slot recipes and literal-sampler SpecIds declared by an override SPIR-V module
// from its `.desc` sidecar (`expected`), decoupling hand-written overrides from translator-version slot renumbering on
// the discarded stock shader while preserving fail-closed validation on non-direct/batched variants and sidecar errors.
inline bool resolve_override_recipes(std::span<const uint32_t> words, const Description* expected,
                                     const Description& live, bool allow_cbv_ubo, bool allow_buf_ssbo, bool batched,
                                     std::vector<CbvUboSlot>& out_cbv_ubo, std::vector<BufSsboSlot>& out_buf_ssbo,
                                     std::vector<LiteralSampler>& out_samplers, std::string& skip_reason) {
    using namespace native_buf;
    out_cbv_ubo.clear();
    out_buf_ssbo.clear();
    out_samplers.clear();
    skip_reason.clear();
    if (words.size() < 5 || words[0] != 0x07230203u) {
        skip_reason = "malformed SPIR-V override";
        return false;
    }
    struct VarBind {
        uint32_t id = 0;
        uint32_t set = ~0u;
        uint32_t index = ~0u;
        bool is_group = false;
    };
    struct GroupDec {
        uint32_t group = 0;
        uint32_t target = 0;
    };
    std::vector<VarBind> vars;
    std::vector<GroupDec> group_decs;
    std::vector<uint32_t> spec_ids;
    auto slot_of = [&](uint32_t id) -> VarBind& {
        for (auto& v : vars) {
            if (v.id == id)
                return v;
        }
        vars.push_back({id, ~0u, ~0u, false});
        return vars.back();
    };
    uint32_t entry_points = 0;
    uint32_t entry_model = ~0u;
    bool uses_psb = false;
    bool has_push_constant = false;
    bool in_functions = false;
    for (size_t i = 5; i < words.size();) {
        const uint32_t wc = words[i] >> 16;
        const uint32_t op = words[i] & 0xffffu;
        if (!wc || wc > words.size() - i) {
            skip_reason = "malformed SPIR-V override";
            return false;
        }
        if (op == 54u) { // OpFunction
            in_functions = true;
            i += wc;
            continue;
        }
        if (in_functions) {
            i += wc;
            continue;
        }
        if (op == 15u) { // OpEntryPoint
            if (wc < 4u) {
                skip_reason = "malformed OpEntryPoint in SPIR-V override";
                return false;
            }
            const char* name = reinterpret_cast<const char*>(&words[i + 3]);
            const size_t max_len = size_t(wc - 3u) * 4u;
            size_t len = 0;
            while (len < max_len && name[len] != '\0')
                ++len;
            if (len == max_len || std::string_view(name, len) != "main") {
                skip_reason = "SPIR-V override entry point is not \"main\"";
                return false;
            }
            ++entry_points;
            entry_model = words[i + 1];
        } else if (op == 17u && wc >= 2u) { // OpCapability
            if (words[i + 1] == 5347u)      // PhysicalStorageBufferAddresses
                uses_psb = true;
        } else if (op == 71u && wc == 4u) { // OpDecorate
            if (words[i + 2] == 1u)         // Decoration::SpecId
                spec_ids.push_back(words[i + 3]);
            else if (words[i + 2] == 33u) // Decoration::Binding
                slot_of(words[i + 1]).index = words[i + 3];
            else if (words[i + 2] == 34u) // Decoration::DescriptorSet
                slot_of(words[i + 1]).set = words[i + 3];
        } else if (op == 73u && wc == 2u) { // OpDecorationGroup
            slot_of(words[i + 1]).is_group = true;
        } else if (op == 74u && wc >= 3u) { // OpGroupDecorate
            const uint32_t grp = words[i + 1];
            for (uint32_t k = 2u; k < wc; ++k)
                group_decs.push_back({grp, words[i + k]});
        } else {
            uint32_t min_wc = 0u;
            switch (op) {
            case 19u: // OpTypeBool
            case 30u: // OpTypeStruct
                min_wc = 2u;
                break;
            case 22u:   // OpTypeFloat
            case 29u:   // OpTypeRuntimeArray
            case 39u:   // OpTypeForwardPointer
            case 4417u: // OpTypeUntypedPointerKHR
                min_wc = 3u;
                break;
            case 21u:   // OpTypeInt
            case 23u:   // OpTypeVector
            case 24u:   // OpTypeMatrix
            case 28u:   // OpTypeArray
            case 32u:   // OpTypePointer
            case 43u:   // OpConstant
            case 59u:   // OpVariable
            case 4418u: // OpUntypedVariableKHR
                min_wc = 4u;
                break;
            default:
                break;
            }
            if (min_wc != 0u && wc < min_wc) {
                skip_reason = "malformed SPIR-V type or variable instruction";
                return false;
            }
            if ((op == 59u || op == 4418u) && words[i + 3] == 9u) // OpVariable / OpUntypedVariableKHR PushConstant
                has_push_constant = true;
        }
        i += wc;
    }
    uint32_t expected_model = ~0u;
    switch (live.stage) {
    case Stage::vertex:
    case Stage::export_vertex:
        expected_model = 0u; // Vertex
        break;
    case Stage::geometry:
        expected_model = 3u; // Geometry
        break;
    case Stage::pixel:
        expected_model = 4u; // Fragment
        break;
    case Stage::compute:
        expected_model = 5u; // GLCompute
        break;
    case Stage::mesh:
        expected_model = 5365u; // MeshEXT
        break;
    }
    if (entry_points != 1u || entry_model != expected_model) {
        skip_reason = "SPIR-V override entry point does not match stage";
        return false;
    }
    for (const auto& gd : group_decs) {
        uint32_t g_set = ~0u;
        uint32_t g_idx = ~0u;
        for (const auto& v : vars) {
            if (v.id == gd.group) {
                g_set = v.set;
                g_idx = v.index;
                break;
            }
        }
        if (g_set == ~0u && g_idx == ~0u)
            continue;
        VarBind& dst = slot_of(gd.target);
        if (g_set != ~0u)
            dst.set = g_set;
        if (g_idx != ~0u)
            dst.index = g_idx;
    }
    std::vector<uint32_t> cbv_slots;
    std::vector<uint32_t> ssbo_slots;
    bool has_set3 = false;
    bool has_non_batch_set2 = false;
    for (const auto& v : vars) {
        if (v.is_group)
            continue;
        if (v.set == 3u) {
            has_set3 = true;
            continue;
        }
        if (v.set != kNativeBufferSet)
            continue;
        if (v.index != 0u && v.index != 1u)
            has_non_batch_set2 = true;
        if (v.index >= kCbvUboBaseBinding && v.index - kCbvUboBaseBinding < kMaxCbvUboSlots)
            cbv_slots.push_back(v.index - kCbvUboBaseBinding);
        else if (v.index >= kBufSsboBaseBinding && v.index - kBufSsboBaseBinding < kMaxBufSsboSlots)
            ssbo_slots.push_back(v.index - kBufSsboBaseBinding);
    }
    auto sort_unique = [](std::vector<uint32_t>& xs) {
        for (size_t i = 1; i < xs.size(); ++i) {
            const uint32_t v = xs[i];
            size_t j = i;
            while (j > 0 && xs[j - 1] > v) {
                xs[j] = xs[j - 1];
                --j;
            }
            xs[j] = v;
        }
        size_t out_n = 0;
        for (size_t i = 0; i < xs.size(); ++i) {
            if (out_n == 0 || xs[i] != xs[out_n - 1])
                xs[out_n++] = xs[i];
        }
        xs.resize(out_n);
    };
    sort_unique(cbv_slots);
    sort_unique(ssbo_slots);
    sort_unique(spec_ids);

    const bool says_native = expected && expected->native_abi;
    if (has_set3 && !says_native) {
        skip_reason = "override declares set 3 bindings without abi native-v1 in .desc";
        return false;
    }
    if (says_native && (!cbv_slots.empty() || !ssbo_slots.empty())) {
        skip_reason = "native-v1 override declares direct CBV/SSBO bindings";
        return false;
    }
    if (batched && says_native) {
        if (uses_psb) {
            skip_reason = "native-v1 batched override uses PhysicalStorageBufferAddresses";
            return false;
        }
        if (has_push_constant) {
            skip_reason = "native-v1 batched override declares push constants (must read Set 2 bindings 0..1)";
            return false;
        }
        if (has_non_batch_set2) {
            skip_reason = "native-v1 batched override declares Set 2 binding outside 0..1";
            return false;
        }
    }
    if ((!cbv_slots.empty() && !allow_cbv_ubo) || (!ssbo_slots.empty() && !allow_buf_ssbo)) {
        skip_reason = batched ? "batched override declares direct CBV/SSBO bindings (must be pure BDA)"
                              : "variant lacks direct CBV/SSBO slots used by override";
        return false;
    }
    if (cbv_slots.empty() && ssbo_slots.empty() && spec_ids.empty())
        return true;
    if (!expected) {
        skip_reason = "missing .desc recipe sidecar for override with direct buffers or SpecIds";
        return false;
    }
    if (expected->root_signature_key != 0 && live.root_signature_key != 0 &&
        expected->root_signature_key != live.root_signature_key) {
        skip_reason = "override .desc root_signature_key disagrees with live shader";
        return false;
    }
    for (uint32_t slot : cbv_slots) {
        const CbvUboSlot* exp_c = nullptr;
        for (const auto& c : expected->cbv_ubo_slots)
            if (c.binding_slot == slot && c.applied)
                exp_c = &c;
        if (!exp_c) {
            skip_reason = "override .desc lacks applied CBV UBO slot declared by override";
            return false;
        }
        out_cbv_ubo.push_back(*exp_c);
    }
    for (uint32_t slot : ssbo_slots) {
        const BufSsboSlot* exp_b = nullptr;
        for (const auto& b : expected->buf_ssbo_slots)
            if (b.binding_slot == slot && b.applied)
                exp_b = &b;
        if (!exp_b) {
            skip_reason = "override .desc lacks applied BUF SSBO slot declared by override";
            return false;
        }
        out_buf_ssbo.push_back(*exp_b);
    }
    for (uint32_t sid : spec_ids) {
        const LiteralSampler* exp_s = nullptr;
        for (const auto& s : expected->samplers) {
            if (s.spec_id == sid) {
                exp_s = &s;
                break;
            }
        }
        if (!exp_s) {
            skip_reason = "override .desc lacks literal sampler recipe for SpecId declared by override";
            return false;
        }
        out_samplers.push_back(*exp_s);
    }
    return true;
}

// Describes a program whose SPIR-V a shader override replaces, without translating it: what the layer needs to bind
// and launch `override_spirv` in place of the translation of `container_bytes` (payload `payload`, falling back to
// payload 0 as a translation does when the container has no such payload). Reads only the container's parts (FSSM
// header, PRIV, ISG1, OSG1, PSV0 and the FSSM parameter table: no machine code is decoded) and the override's own
// words: its stage (which must be the container's), workgroup, subgroup needs, group-shared bytes, the extensions and
// features its capabilities need, whether it stores through a device address, and the stage interface it declares.
// `exp_desc` is the override's `.desc` recipes (parse_override_desc_recipes): its `wave_groups`. The slot recipes of
// profile-guided specialization, declared buffer slots and the CBV/SSBO/sampler recipes stay empty (the override's
// own come from resolve_override_recipes). `device_subgroup_size` is Input::subgroup_size's (0: the default 32).
// False with `out_refusal` (and `out_desc` cleared) for a container or module it cannot describe.
bool inspect_override_container(std::span<const uint8_t> container_bytes, uint32_t payload,
                                uint32_t device_subgroup_size, std::span<const uint32_t> override_spirv,
                                const Description& exp_desc, Description& out_desc, Refusal& out_refusal);

// Adds OMSetSampleMaskX coverage and late depth/stencil behavior to a compiled fragment override.
// On failure, returns false with a reason and leaves the SPIR-V unchanged.
bool inject_quad_sample_mask_prologue(std::vector<uint32_t>& spirv, std::string& err);

// Rewrites a fragment shader override compiled with `SV_Target0` (Location 0) and `SV_Target1` (Location 1) into
// Vulkan dual-source blending outputs (`Location 0, Index 0` and `Location 0, Index 1`) when bound to a dual-source
// blend pipeline (`ctx.dual_src_blend == true`). Idempotent if already decorated with Index 1 or single-target.
inline bool patch_override_dual_src_blend(std::vector<uint32_t>& words) {
    if (words.size() < 5 || words[0] != 0x07230203u)
        return false;
    struct OutDec {
        uint32_t var_id = 0;
        size_t loc_pos = 0;
        uint32_t loc_val = ~0u;
        bool has_index = false;
    };
    std::vector<uint32_t> output_vars;
    std::vector<OutDec> decs;
    auto dec_of = [&](uint32_t id) -> OutDec& {
        for (auto& d : decs) {
            if (d.var_id == id)
                return d;
        }
        decs.push_back({id, 0, ~0u, false});
        return decs.back();
    };
    for (size_t i = 5; i < words.size();) {
        const uint32_t wc = words[i] >> 16;
        const uint32_t op = words[i] & 0xffffu;
        if (!wc || wc > words.size() - i)
            return false;
        if (op == 54u) // OpFunction
            break;
        if (op == 59u && wc >= 4u && words[i + 3] == 3u) // OpVariable StorageClass::Output
            output_vars.push_back(words[i + 2]);
        else if (op == 71u && wc == 4u) { // OpDecorate
            if (words[i + 2] == 30u) {    // Decoration::Location
                auto& d = dec_of(words[i + 1]);
                d.loc_pos = i;
                d.loc_val = words[i + 3];
            } else if (words[i + 2] == 32u) { // Decoration::Index
                dec_of(words[i + 1]).has_index = true;
            }
        }
        i += wc;
    }
    auto is_output = [&](uint32_t id) {
        for (uint32_t ov : output_vars)
            if (ov == id)
                return true;
        return false;
    };
    const OutDec* loc0 = nullptr;
    const OutDec* loc1 = nullptr;
    for (const auto& d : decs) {
        if (!is_output(d.var_id))
            continue;
        if (d.loc_val == 0u)
            loc0 = &d;
        else if (d.loc_val == 1u)
            loc1 = &d;
    }
    if (!loc1 || loc1->has_index)
        return false;
    const uint32_t loc1_id = loc1->var_id;
    const size_t loc1_pos = loc1->loc_pos;
    const uint32_t loc0_id = loc0 ? loc0->var_id : 0u;
    const bool add_loc0_idx = loc0 && !loc0->has_index;
    words[loc1_pos + 3] = 0u; // Location 1 -> Location 0
    std::vector<uint32_t> extra;
    extra.reserve(add_loc0_idx ? 8u : 4u);
    extra.push_back((4u << 16) | 71u);
    extra.push_back(loc1_id);
    extra.push_back(32u); // Decoration::Index
    extra.push_back(1u);
    if (add_loc0_idx) {
        extra.push_back((4u << 16) | 71u);
        extra.push_back(loc0_id);
        extra.push_back(32u); // Decoration::Index
        extra.push_back(0u);
    }
    words.insert(words.begin() + static_cast<std::ptrdiff_t>(loc1_pos + 4), extra.begin(), extra.end());
    return true;
}

class Translator {
  public:
    Translator();
    ~Translator();
    Translator(const Translator&) = delete;
    Translator& operator=(const Translator&) = delete;

    // Translates one program. Returns false when it is refused (out.refusal says why; out.spirv is empty).
    bool translate(const Input& in, Output& out);

    // Translates `in` and its quad-sample-mask sibling (`in` with quad_sample_mask set) from one front end (decode,
    // control flow, lifting, IR passes, structuring); only emission runs twice. `out` and `qsm_out` are what translate()
    // makes of each input, byte for byte (Prepare builds both for every pixel program). Returns translate(in)'s result;
    // qsm_ok is translate()'s result for the sibling. With in.quad_sample_mask already set, two plain translations.
    bool translate_qsm_pair(const Input& in, Output& out, Output& qsm_out, bool& qsm_ok);

    // Translates the generic variant (auto_cbv_ubo=false, auto_buf_ssbo=false) and the direct-buffer variant
    // (auto_cbv_ubo, auto_buf_ssbo) from a single front-end, IR pass pipeline, structurization, and wave-mode pass.
    // Both outputs ignore any explicit cbv_ubo_slots/buf_ssbo_slots on `generic_in`.
    // When direct-buffer planning promotes zero CBV UBO slots and zero BUF SSBO slots (or auto promotion is disabled
    // by flags, compute_shell, or batched_compute_dispatch), skips the second lowering/emit/GVN pass, sets
    // `direct_same_as_generic = true`, populates `direct_out.key` and `direct_out.instructions` to match a standalone
    // translate() call, and leaves `direct_out.spirv`/`direct_out.desc` empty so callers can reuse `generic_out`.
    // Returns false on refusal (setting generic_out.refusal and direct_same_as_generic = false).
    bool translate_dual(const Input& generic_in, bool auto_cbv_ubo, bool auto_buf_ssbo, Output& generic_out,
                        Output& direct_out, bool& direct_same_as_generic) const;

    // For tests: raw machine code of a given stage and lane count, without a container, in the compute test shell.
    // Of `switches`, the shared option switches (fast_f16_cvt, fast_fp_ftz,
    // aligned_wide_loads, caps, fast_math) and `debug` apply.
    bool translate_code(std::span<const uint8_t> code, Stage stage, int wave, Output& out,
                        bool device_flushes_denormals = false, bool loop_guard = false, uint32_t subgroup_size = 0,
                        bool device_fma = false, bool device_contracts_const_mul = false,
                        bool exact_intersection = false, bool device_float16 = false, bool device_float16_szinp = false,
                        const Input& switches = {});

    // For tests: the control-flow-only module of raw machine code (every block empty, each conditional branch on a
    // bit of a 4-byte push constant, one invocation): the structuring's constructs and ladders alone, for spirv-val and
    // pipeline creation over every reducible program. Refuses only for the walk's and the graph's reasons.
    bool translate_structure(std::span<const uint8_t> code, int wave, Output& out);

    // The rect-list geometry stage (design 5.8) for a vertex program's outputs (its Description::outputs).
    static bool rect_list_stage(const std::vector<Element>& vs_outputs, Output& out);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace xlat
