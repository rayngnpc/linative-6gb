// ===================================================================================================================
// xlat::ir — Frozen Intermediate Representation Specification for the RDNA2 -> SPIR-V Translator
// ===================================================================================================================
//
// This header is the contract between the lifter (ir_lift.cpp), analysis & simplification passes (src/ir/pass_*.cpp),
// and the family SPIR-V emitters (src/ir/emit_*.cpp). All new translator components build against this specification.
//
// 1. CORE FORM: TYPED SSA OVER CFG
// -------------------------------------------------------------------------------------------------------------------
// - Every instruction has a unique 1-based ValueId (0 = invalid / absent).
// - Every value has an explicit static type `Ty` (Void, B1, U32, F32, U64, F64, F16, Mask, Tuple).
// - Basic blocks (`IrBlock`) mirror the reducible `xlat::Cfg` (node splitting happens in `cfg.cpp` before lifting,
//   structuring happens in `cfg.cpp` last, right before SPIR-V emission).
// - Every block holds:
//     * `phis`:  Op::Phi instructions at block entry (one (val, pred) pair per `blocks[b].preds` entry).
//     * `body`:  ordinary SSA instructions in program order.
//     * `term`:  exactly one terminator (`Branch`, `CondBranch`, or `Return`).
// - Constants (`Const32`, `Const64`, `ConstBool`, `MaskConst`), launch inputs (`Entry`, `MaskEntry`), and explicit
//   unwritten-register reads (`Undef`) are hoisted to block 0 (`entry_values`) and dominate every block.
// - Reads-before-writes (RBW) & Op::Undef: an unwritten register at launch lifts to an explicit `Op::Undef` SSA value
//   (tagged with the architectural register number). `Op::Undef` denotes ONE fixed per-lane value observed identically
//   by every use (so repeated reads in a waterfall agree and terminate); writers emit constant `0` of the matching
//   type. Writer contract (R-1): `pass_exec_rbw` does NOT prove `Op::Undef`-tainted paths infeasible; an
//   `Op::Undef`-derived address is safe ONLY when the memory access is predicated under `exec` (so inactive lanes do
//   not touch memory) or routed through the straight-line safe address of design 5.2 (invariant 6 in spv_emit.h).
//   Cross-file soundness contract for `pass_exec_rbw`'s `inactive_lanes_dead` elision (verified at trunk):
//     (a) Every predicated value-producing op either touches memory only under its own `exec_b1`
//     (`ImgLoad`/`ImgAtomic`/
//         `BvhIntersect`) or uses an address bounded/safe on every lane (`BufLoad`/`GlobalLoad` straight-line safe-addr
//         select, `LdsRead` range-checked or all-lane-proven `IF_LdsInBounds`, explicit-LOD `ImgSample` safe on any
//         coords).
//     (b) Any new cross-lane op (or op observing neighbor lanes, e.g. implicit-LOD derivatives or `WorkgroupAny`) added
//         to `Op` MUST be added to `is_cross_lane_op()` in `pass_exec_rbw.cpp`.
//     (c) The lifter MUST always populate the explicit `exec_b1` operand on every predicated store, export, atomic,
//     load,
//         and image op; `inactive_lanes_dead` rejects any predicated effect/load whose `exec_b1` operand is missing
//         (0).
// - Long jumps (`s_getpc_b64 + s_add/sub + s_addc/subb + s_setpc_b64`) are lifted faithfully: the PC-pair arithmetic
//   runs in SSA, and `s_setpc_b64` lifts to `Op::Branch` to the resolved target block in `Cfg`.
//
// 2. UNIFORMITY / DIVERGENCE LATTICE (`Scope`)
// -------------------------------------------------------------------------------------------------------------------
// Every SSA value carries a uniformity `Scope` computed to a fixed point by one unified analysis:
//   Thread (0) < Quad (1) < Subgroup (2) < ConsoleWave (3) < Workgroup (4) < Global (5)
//   - Thread:       may vary across lanes of a quad/subgroup/wave (VGPR launch inputs, atomics, divergent loads).
//   - Quad:         uniform across the 4 lanes of a 2x2 pixel/compute quad (quad broadcasts, WQM).
//   - Subgroup:     uniform across the host device's hardware subgroup (32 lanes on RTX 5080, 64 on Radeon RADV).
//   - ConsoleWave:  uniform across all 32 or 64 lanes of one console wave (ReadFirstLane, MaskAny, wave index).
//   - Workgroup:    uniform across all console waves of one workgroup (WorkgroupId, WorkgroupAny, mesh group ID).
//   - Global:       uniform across the entire dispatch/draw (constants, root arguments, UBO loads from root args).
// One lattice serves every downstream consumer:
//   * `Scope >= Subgroup`    -> own-half / single-subgroup uniformity on 32-lane hardware.
//   * `Scope >= ConsoleWave` -> `ReadFirstLane(x)` collapses to `x`; scalar branches are wave-uniform in convergent
//                               modes (in `Independent` mode, a Phi control-dependent on a non-constant `MaskAny`
//                               becomes per-lane on the host — see C-3).
//   * `Scope >= Workgroup`   -> `IrBlock::group_uniform`: EVERY host invocation of the workgroup executes this block
//                               the same number of times in EVERY emitted mode (`Independent`, `SubgroupConvergent`,
//                               `WorkgroupLockstep`). Guaranteed because `MaskFromBits`/`MaskBfm` are capped at
//                               `ConsoleWave`, so any `Ty::Mask` with `Scope >= Workgroup` holds the exact same bit in
//                               every lane of the workgroup (all-0 or all-1). Safe for workgroup barriers & v_xchg.
//   * `Scope >= Quad`        -> quad-uniform control flow / derivatives (`QuadDerivativesKHR`).
//
// Memory-load uniformity rule (U2-2c, U2-3):
//   - Vector/image/BVH loads (`BufLoad`, `BufLoadFmt`, `GlobalLoad`, `ImgLoad`, `ImgSample`, `BvhIntersect`) are
//     `Scope::Thread` whenever the module contains ANY live memory store or atomic (excluding LDS, since `LdsRead` is
//     always `Scope::Thread`) OR carries `IF_Glc`.
//   - Assumption (by name): a non-`IF_Glc` scalar load (`SLoad`/`SBufferLoad`) reads memory that no wave of the same
//     dispatch writes (on RDNA2 scalar loads are unordered against vector stores, so the compiler only emits them for
//     constant/read-only data). Any `IF_Glc` scalar load is `Scope::Thread`.
//
// 3. EXEC, LANES, AND MASKS (INCLUDING 64-LANE CONSOLE WAVES ON 32-LANE / 8-LANE HARDWARE)
// -------------------------------------------------------------------------------------------------------------------
// `Ty::Mask` is a first-class wave lane-mask type (32 bits in wave32, 64 bits in wave64). `exec` is NEVER an implicit
// global side-channel: it is a regular SSA value of type `Ty::Mask`.
//   - Predicated VGPR writes lift to `Op::LaneSelect(Op::MaskLaneBit(exec), new_val, old_val)`.
//   - Side-effecting memory/LDS/image/export/message ops take `exec` (or `MaskLaneBit(exec)`) as an explicit operand.
//   - Mask algebra (`MaskAnd`, `MaskOr`, `MaskXor`, `MaskAndN2`, `MaskNot`, `MaskSelect`, `MaskBfm`, `Phi(Mask)`) stays
//     abstract in `Ty::Mask`; ballot (`MaskFromLane`) and inverse-ballot (`MaskLaneBit`) are explicit boundaries.
//   - `v_xchg` (wave64-on-32 cross-half exchange): Workgroup-scope `u32[2 * ceil(workgroup_threads / 64)]`, separate
//     from the program's `v_lds`, whose byte size (`8 * ceil(wg_threads / 64)`) is added to
//     `Description::shared_bytes`.
//   - Pixel-stage `MaskLo`/`MaskHi` (no Workgroup memory, e.g. 21845): uses `OpGroupNonUniformBallot` masked to the
//     active quad (bits 0..3 in quad model) or the 32-lane subgroup under `SubgroupConvergent`
//     (`required_subgroup_size=32` on real GPUs; on llvmpipe sg=8 only quad bits 0..3 are populated).
//
// Inverse-ballot cancellation (valid in ALL wave modes):
//   `MaskLaneBit(MaskFromLane(b))` -> `b` (and distributes through `MaskAnd/Or/Xor/AndN2/Not/Select/Bfm/Phi`).
//
// Three execution modes (`WaveMode`), selected after uniformity, inverse-ballot cancellation, waterfall erasure, and
// sound LDS independence analysis:
//   (A) `WaveMode::Independent`:
//       No surviving cross-lane ops, no unbarriered cross-half LDS hazard (R4), and no `Mask` escapes to wave data.
//       Every `Ty::Mask` lowers to per-lane `Ty::B1`; zero subgroup ops, zero `requiredSubgroupSize`.
//   (B) `WaveMode::SubgroupConvergent`:
//       Requires `SPV_KHR_subgroup_uniform_control_flow` + `REQUIRE_FULL_SUBGROUPS_BIT` + `requiredSubgroupSize`
//       (32 or 64). Surviving `Ty::Mask` materializes as `u32` (wave32) or `u64` (wave64; exchanged via `v_xchg` when
//       host subgroup < 64). Every `v_xchg` barrier sits inside a Group-Uniform (`Scope >= Workgroup`) block.
//       Subgroup-uniform control-flow invariant (guaranteed by lifter + passes, relied on by `spv_lds_io.cpp` for
//       `IF_LdsSyncSubgroup` without a per-block subgroup-uniform flag): in `SubgroupConvergent` and
//       `WorkgroupLockstep`, NO `Op::CondBranch` may branch on a per-lane (`Scope < Subgroup`) condition.
//         1. Every lifted `Op::CondBranch` comes from a scalar RDNA2 branch (`s_cbranch_scc0/1`, `s_cbranch_execz/nz`,
//            `s_cbranch_vccz/nz`), whose condition is computed solely from SGPRs / `Op::MaskAny` (all wave-uniform,
//            `Scope >= ConsoleWave >= Subgroup`, and `Op::Undef` lowers to constant `0`).
//         2. No pass may turn a `CondBranch` condition into a per-lane value in convergent modes: `pass_masks` never
//            rewrites `Op::MaskAny` to `Op::MaskLaneBit`, and `pass_waterfall` must never erase a loop if a branch
//            (or LDS/barrier op) inside or after it depends on the per-lane waterfall value.
//         3. Any intra-op per-lane `exec_guard_begin` branch is emitted by the writer AFTER `IF_LdsSyncSubgroup` /
//            `IF_LdsSyncWorkgroup` barriers (never wrapping a barrier).
//   (C) `WaveMode::WorkgroupLockstep` (solves wave64-on-32 cross-half-in-non-GU, e.g. 22461/22462, 689/690/691):
//       Structured as a tree of `LockstepRegion`s on `IrModule` (`regions`, supporting nesting such as 689's loop
//       +09c8..+0b1c inside non-GU `if` +09a0). Each region maintains a per-wave `B1` predicate `live` (distinct from
//       architectural `exec`, so `s_or_saveexec -1` inside a predicated-off wave cannot re-enable side effects!):
//         * Side effects (stores, atomics, exports, messages) and architectural `exec` writes inside the region are
//           ANDed with `live`; live-out scalars & VGPRs are selected by `live` at the region exit.
//         * Kind 1 (`RegionKind::ConvergentEnvelope` — acyclic non-GU `if`, e.g. 22461/22462): all waves enter with
//           `live = guard` and arrive at every `v_xchg` Workgroup barrier together.
//         * Kind 2 (`RegionKind::WorkgroupLockstepLoop` — non-GU loop, incl. multi-exit loops like 689): all exits
//           clear `live` and merge into a single loop latch testing `Op::WorkgroupAny(live_next)` (`Scope::Workgroup`),
//           so every wave in the workgroup executes the exact same trip count in lockstep.
//
// Pass-provenance contract (`IrModule::passes_run` / `PassBit`):
//   What nothing has checked MUST be refused by name, never silently accepted. Each analysis/verification pass sets
//   its `PassBit` in `IrModule::passes_run` (both inside `run_ir_passes` and inside the pass itself).
//   In native shells (`!ir.compute_shell`), when a program needs a safety check whose pass has NOT run:
//     - `ir.uses_lds` with wave64 at subgroup < 64 (or any shared-memory hazard check) and `(ir.passes_run & Pass_Lds)
//     == 0`:
//       refuse by name ("shared-memory hazard check (pass_lds) has not run").
//     - Any `Op::Barrier` or wave64 cross-half op at subgroup < 64 with `(ir.passes_run & Pass_Lockstep) == 0`:
//       refuse by name ("cross-half / barrier uniformity check (pass_lockstep) has not run").
//     - Image loads (`Op::ImgLoad`) relying on `IF_StorageSlot` when `(ir.passes_run & Pass_Origins) == 0`:
//       refuse by name ("descriptor origin check (pass_origins) has not run").
//     - `Stage::pixel` wave/quad operations when `(ir.passes_run & Pass_Quad) == 0` or `!ir.quad_sound`:
//       refuse by name ("pixel quad check (pass_quad) has not run / refused").
//
// Pixel-stage mask & quad contract (`Stage::pixel`, `pass_quad.cpp`, `spv_wave.cpp`):
//   1. Mask representation: whenever a pixel mask reaches a lane-to-scalar op (`MaskAny`, `MaskPopCount`,
//      `MaskFirstOne`, `MaskLo`, `MaskHi`, `MaskEq`, `MaskNe`) whose bits past the quad (lanes 4..wave-1) are NOT
//      statically resolved by `pass_quad`, the pixel program runs in `SubgroupConvergent` (`is_quad_model = true`),
//      where `Ty::Mask` is a full `u32` (w32) or `u64` (w64) integer: `quad_ballot` puts 0 in bits 4..wave-1,
//      `MaskConst(true)` puts 1 there, bitwise `MaskNot`/`MaskAnd`/etc. carry the outside bits exactly, and
//      `MaskAny` tests `mask != 0`. In `WaveMode::Independent`, `Ty::Mask` is per-lane `B1`, valid ONLY when
//      `pass_quad` has proved every `MaskAny` via `IF_QuadOutsideZero` (`quad_any_b1`) or `IF_QuadOutsideOne` (`true`)
//      and no mask escapes to wave data.
//   2. Pass facts recorded by `pass_quad`:
//      - `IrModule::quad_sound`: true iff the pixel program passes the quad screen (no `QU` mask reaching a scalar op).
//      - `IF_QuadOutsideZero` / `IF_QuadOutsideOne`: on `MaskAny` / `MaskPopCount` / `MaskFirstOne` when bits 4..wave-1
//        are proven all-0 or all-1.
//      - `IF_QuadWwmIdentity` + `IrModule::quad_outside_identity[id]`: on `ReadLane` (lane >= 4), `PermLaneX16`,
//        `DsSwizzle`, `Dpp16`, `Dpp8` inside a recognised WWM reduction window; maps `id` to the 32-bit identity word
//        returned for reads past the quad (0 if absent).
//
// 4. SOUNDNESS CONDITIONS (SECOND READING R2–R6 + FREEZE-REVIEW B1–B4, S1–S7)
// -------------------------------------------------------------------------------------------------------------------
// - Float output modifiers (B3): `vout()` emits explicit `Op::FOutMod` (omod 1..3: NaN passthrough, -0 -> +0, FTZ)
//   and `Op::FClamp01` (DX10 [+0.0, 1.0]: NaN/-0/denorm -> +0.0) on every f32 result including VOP3P.
// - Signalling-NaN float constants (3-device probe `fce80158`): run-time values keep every bit through f32 OpSelect,
//   OpPhi, and Function variables on llvmpipe, Radeon, and RTX 5080, as do denormal/-0/qNaN OpConstant %float, EXCEPT
//   NVIDIA quiets signalling-NaN OpConstant %float (e.g. 0x7f800001 -> 0x7fc00001). Rule for EVERY pass and writer:
//   a float constant whose 32-bit pattern is a signalling NaN (`is_snan32(bits)`) MUST be emitted as an integer
//   `OpConstant %u32` + `OpBitcast %float`, NEVER as `OpConstant %float`, and no pass may fold
//   `Bitcast(F32, Const32(U32, snan))` into `Const32(F32, snan)`.
// - Half-float & 16-bit operands (B2): `F16*`, `F16Cmp`, `PackF16`, `CvtF32F16`, `ICmp16`, `IAddU16`, `ILShr16`
//   receive raw 32-bit words; inline float constants (240..248) arrive ALREADY converted to binary16; `imm` holds
//   normalized `opsel`/`neg`/`abs`/`clamp`/`keep_hi` across VOP1/VOP2/VOPC/VOP3/SDWA/DPP (0 where the encoding has
//   none, with SDWA WORD_0/WORD_1 normalized into `opsel`).
// - DPP16 (B1): `Op::Dpp16` takes `(src0, exec)` and returns `Tuple(U32 value, B1 write_ok)` combining `bound_ctrl:0`,
//   `fi:0`, `row_mask`, and `bank_mask`; the lifter ANDs `write_ok` into the destination's `LaneSelect`.
// - R2 / R3: `CvtF16F32NoNaN` is legal ONLY when input is proven non-NaN AND bounded in `[-65504.0f, +65504.0f]`.
// - R4 (S4): Every `ds_*` op carries explicit byte width (`1, 2, 4, 8`) and byte offset. Unproven wave64 cross-half
//   LDS pairs force `WaveMode::WorkgroupLockstep` with a Workgroup barrier at the hazard (never plain
//   `SubgroupConvergent` on 32-lane hardware).
// - R5: `LaneSelect(e, new, old)` may be stripped ONLY when `e` is in `known_true_b1[b]` or when `old` is `Op::Undef`
//   and no inactive lane can observe the value.
// - R6: Lifting NEVER erases waterfalls; strict waterfall erasure runs as a separate pass.
// - Lifter refusals (S5): the lifter refuses encodings today's translator refuses (`s_setreg_b32` except POPS_PACKER,
//   MODE writes outside [3:2] or invalid rounding, `buf_lds`/`buf_tfe`, `mimg_tfe`/`mimg_lwe`, `ds_gds`, VOP3
//   clamp/omod on `v_cvt_f16_f32`, omod on 16-bit float ops, SDWA/VOP3 modifiers on `v_add_nc_u16`/`v_lshrrev_b16`,
//   and SDWA byte/sext on 16-bit integer compares).
//
// 5. CONTRACT WITH LAYERS ABOVE (`include/xlat/translator.h`)
// -------------------------------------------------------------------------------------------------------------------
// - 48-bit pointer sign-extension (RADV): every 48-bit GPU address (including `global_*` addresses, per measured
//   hardware behavior) takes bits 47:0 and sign-extends bit 47 via `Op::Addr48SignExt(lo, hi)`.
// - Mesh workgroups & subgroups: 1 console mesh group (128x1x1) = 1 Vulkan mesh workgroup (128x1x1).
//   `Independent` -> `full_subgroups=false, required_subgroup_size=0`;
//   `SubgroupConvergent`/`WorkgroupLockstep` -> `full_subgroups=true, required_subgroup_size=(sg==64?64:32)`.
// - 64-bit atomic image views (`image_atomic_umax dmask:0x3`): descriptor-origin pass records every `Atomic64Slot`
//   `(root_param, byte_offset, dynamic)` for `Description`, while the shader reads the `R64_UINT` view from T# word 6.
// - Rect-list location packing (RADV): `IrModule` tracks exact exported/imported signature elements so
// `rect_list_stage`
//   and the stage location table can pack locations inside `0..15` for RADV's 16-location geometry-input limit.
// ===================================================================================================================
#pragma once

#include "cfg.h"
#include "container.h"
#include "decode.h"
#include "known_bits.h"
#include "parts.h"

#include <xlat/translator.h>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace xlat::ir::mem {
struct DescPlan; // desc_plan.h
}

namespace xlat::ir {

using ValueId = uint32_t; // 1-based index into IrModule::insts (0 = invalid / absent)
using BlockId = uint32_t; // 0-based index into IrModule::blocks (0 = entry)

// True iff 32-bit pattern `bits` is an IEEE binary32 signalling NaN (exp==0xff, mant!=0, quiet bit 22 == 0).
inline constexpr bool is_snan32(uint32_t bits) {
    return (bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0 && (bits & 0x00400000u) == 0;
}

enum class Ty : uint8_t {
    Void = 0,
    B1,    // per-lane boolean (1 bit per invocation)
    U32,   // 32-bit raw/unsigned/signed word
    F32,   // 32-bit IEEE binary32 float
    U64,   // 64-bit unsigned integer / GPU address / 64-bit atomic value
    F64,   // 64-bit IEEE binary64 float
    F16,   // 16-bit IEEE binary16 scalar float
    Mask,  // wave-wide lane mask (32 bits in wave32, 64 bits in wave64)
    Tuple, // multi-value result unpacked via Op::Extract(tuple, index)
    U32x4, // 4-wide u32 vector (Low_Img 4-channel load/gather results merged as one vector Phi)
};

enum class Scope : uint8_t {
    Thread = 0,      // varies per invocation
    Quad = 1,        // uniform across 2x2 quad
    Subgroup = 2,    // uniform across host device subgroup (32 on RTX 5080, 64 on RADV)
    ConsoleWave = 3, // uniform across all 32 or 64 lanes of one console wave
    Workgroup = 4,   // uniform across all waves of one workgroup (GU)
    Global = 5,      // uniform across the entire dispatch/draw
};

enum class WaveMode : uint8_t {
    Independent = 0,        // 1 invocation/lane, Mask -> B1, zero subgroup ops
    SubgroupConvergent = 1, // full subgroups, wave-wide Mask, cross-half only in GU blocks
    WorkgroupLockstep = 2,  // SubgroupConvergent + ConvergentEnvelope / WorkgroupLockstepLoop for non-GU cross-half
};

// Provenance bits recorded in `IrModule::passes_run` so shells refuse unchecked hazards by name.
enum PassBit : uint32_t {
    Pass_Waterfall = 1u << 0,
    Pass_Masks = 1u << 1,
    Pass_Exec = 1u << 2,
    Pass_Uniformity = 1u << 3,
    Pass_Fold = 1u << 4,
    Pass_Origins = 1u << 5,   // pass_origins ran: mem_origins, IF_RangeDirect, IF_StorageSlot, atomic64_slots valid
    Pass_Lds = 1u << 6,       // pass_lds ran: lds_wave_independent & IF_LdsSync* hazard barriers are valid
    Pass_Lockstep = 1u << 7,  // pass_lockstep ran: IF_PerLane, IF_HalfLocal, regions[], and lockstep_* facts are valid
                              // (never sets wave_mode or refuses)
    Pass_Quad = 1u << 8,      // pass_quad ran: quad_sound, IF_QuadOutside*, IF_QuadWwmIdentity are valid
    Pass_Outline = 1u << 9,   // pass_outline ran: repeated SESE regions outlined into IrModule::outlined[]
    Pass_RayQuery = 1u << 10, // pass_rayquery ran: proven bvh64 traversal loops replaced with Op::RayQuery
};

enum class RegionKind : uint8_t {
    Normal = 0,
    ConvergentEnvelope = 1,    // non-GU acyclic `if` predicated so all waves hit v_xchg barriers together
    WorkgroupLockstepLoop = 2, // non-GU loop with latch OR-reduced via Op::WorkgroupAny
};

enum class EntryKind : uint8_t {
    None = 0,
    RootArg,         // idx = dword index in P[0..n), sub = ArgKind
    DriverZero,      // idx = driver SGPR 0..arg_base-1 (0)
    ResBase,         // u64 resource heap base
    SmpBase,         // u64 sampler heap base
    SafeAddr,        // u64 always-readable 8-byte safe word (design 5.2)
    RootTableAddrLo, // builder launch s0
    RootTableAddrHi, // builder launch s1
    GroupId,         // idx = 0,1,2 (x,y,z)
    ThreadId,        // idx = 0,1,2 (v0,v1,v2)
    LaneId,          // 0..wave-1
    WaveId,          // wave index within workgroup (0..1 in mesh)
    MeshGroupId,     // mesh v5 (128*group in every lane; q76)
    MeshStateReg,    // mesh s3 (wave_id << 24 | prims << 8 | verts)
    VertexId,        // vertex v0 (VertexIndex - BaseVertex)
    InstanceId,      // vertex v3 (InstanceIndex - BaseInstance)
    ExportStateReg,  // export_vertex s3
    GsOutBase,       // geometry s2
    GsStateReg,      // geometry s3
    GsDriverRecLo,   // geometry s8
    GsDriverRecHi,   // geometry s9
    GsVertOff01,     // geometry v0
    GsVertOff2,      // geometry v1
    GsPrimId,        // geometry v2
    PrimMask,        // pixel primitive mask SGPR
    PopsOverlap,     // pixel POPS overlap SGPR
    InterpI,         // pixel v0 perspective I
    InterpJ,         // pixel v1 perspective J
    FragCoord,       // pixel position component idx = 0..3 (x,y,z,w; console POS_W is clip w = 1/FragCoord.w)
    FrontFacing,     // pixel FrontFacing (~0u or 0)
    ComputeTestSgpr, // compute test shell input SGPR idx = 0..127
    ComputeTestVgpr, // compute test shell input VGPR idx = 0..255
    ComputeTestScc,  // compute test shell input SCC (B1)
};

enum class CmpPred : uint8_t {
    // Integer (matches ICmp / ICmp64 / ICmp16)
    F = 0,
    LT = 1,
    EQ = 2,
    LE = 3,
    GT = 4,
    NE = 5,
    GE = 6,
    T = 7,
    // Float ordered/unordered (matches RDNA2 VOPC 0..15)
    FL_F = 0,
    FL_LT = 1,
    FL_EQ = 2,
    FL_LE = 3,
    FL_GT = 4,
    FL_LG = 5,
    FL_GE = 6,
    FL_O = 7,
    FL_U = 8,
    FL_NGE = 9,
    FL_NLG = 10,
    FL_NGT = 11,
    FL_NLE = 12,
    FL_NEQ = 13,
    FL_NLT = 14,
    FL_TRU = 15,
};

enum class AtomicOp : uint8_t {
    Add = 0,
    Sub,
    And,
    Or,
    UMin,
    UMax,
    SMin,
    SMax,
    FMin,
    FMax,
    Swap,
    CmpSwap,
};

enum class ImgSampleKind : uint8_t {
    Sample = 0, // implicit LOD
    SampleB,    // implicit LOD + bias
    SampleO,    // implicit LOD + offset
    SampleL,    // explicit LOD
    SampleLZ,   // explicit LOD = 0
    SampleCLZ,  // depth-compare LOD = 0
    SampleD,    // explicit gradients
    SampleDCL,  // explicit gradients + min LOD clamp
    Gather4LZ,  // gather LOD = 0
    Gather4LZO, // gather LOD = 0 + offset
    Gather4L,   // gather explicit LOD
    Gather4LO,  // gather explicit LOD + offset
    GetLod,     // implicit LOD query
};

enum class Op : uint16_t {
    Invalid = 0,
    Nop,

    // --- Constants, Entry, SSA, Conversions of Representation ---
    Const32,       // ty: U32 or F32; imm: 32-bit pattern
    Const64,       // ty: U64 or F64; imm: 64-bit pattern
    ConstBool,     // ty: B1; imm: 0 or 1
    Undef,         // ty: U32/B1/Mask; imm: architectural register number (RBW tracking!)
    Entry,         // ty: varies; imm: EntryKind | (idx << 8) | (arg_kind << 24)
    Phi,           // ty: any non-Void; extra = [val0, pred0, val1, pred1, ...]
    Copy,          // ty: same as args[0]
    Bitcast,       // ty: target scalar type; args[0]: source
    Extract,       // ty: element type (U32/B1/Mask); args[0]: Tuple; sub: element index
    Addr48SignExt, // ty: U64; args[0]: lo U32, args[1]: hi U32 -> sign-extends bit 47 (RADV-safe!)
    Pack64,        // ty: U64; args[0]: lo U32, args[1]: hi U32 -> full 64-bit (lo | hi<<32)
    Lo32,          // ty: U32; args[0]: U64 -> low 32 bits
    Hi32,          // ty: U32; args[0]: U64 -> high 32 bits
    GetPc64,       // ty: U64; imm: byte offset + 4 -> kPcBase + imm (matched by code-table loads)

    // --- Control Flow & Synchronization ---
    Branch,     // ty: Void; imm: target BlockId
    CondBranch, // ty: Void; args[0]: cond (B1); imm: taken | (fall << 32); sub: BranchHint
    Return,     // ty: Void
    Barrier, // ty: Void; sub: BarrierScope (0=Workgroup default from s_barrier, 1=Subgroup); passes may insert in any
             // block body
    SendMsg, // ty: Void; args[0]: m0 U32, args[1]: exec Mask; imm: simm16 (GS_ALLOC_REQ / GS emit/cut / POPS)
    VertexFetch, // ty: Tuple; args[0]: v0 (vertex id), args[1]: v3 (instance id or 0); imm: vgpr count
    SetRegMode,  // ty: Void; imm: simm16 (records FP16/FP64 rounding mode change)
    Param,       // ty: parameter's; imm: parameter index inside an OutlinedFn
    Call,        // ty: Void, single ty, or Tuple of return tys; imm: OutlinedFn index; extra: args; nresults: return
                 // count (non-pure / side-effecting, Scope::Thread)

    // --- First-Class Wave Masks & Cross-Lane Operations ---
    MaskConst,    // ty: Mask; imm: 0 or ~0ull
    MaskEntry,    // ty: Mask; launch exec mask
    MaskFromLane, // ty: Mask; args[0]: per-lane B1 -> wave ballot
    MaskFromBits, // ty: Mask; args[0]: lo U32, args[1]: hi U32 (0 in wave32) -> raw bits to Mask
    MaskBfm,      // ty: Mask; args[0]: width U32, args[1]: offset U32 (`s_bfm_b64`)
    MaskAnd,      // ty: Mask; args[0..1]: Mask
    MaskOr,       // ty: Mask; args[0..1]: Mask
    MaskXor,      // ty: Mask; args[0..1]: Mask
    MaskAndN2,    // ty: Mask; args[0]: a Mask, args[1]: b Mask -> a & ~b
    MaskNot,      // ty: Mask; args[0]: Mask
    MaskSelect,   // ty: Mask; args[0]: cond B1, args[1]: t Mask, args[2]: f Mask
    MaskWqm,      // ty: Mask; args[0]: Mask (`s_wqm_b32/b64`)
    MaskLaneBit,  // ty: B1;   args[0]: Mask -> THIS lane's bit (inverse ballot!)
    MaskAny,      // ty: B1;   args[0]: Mask -> any lane in console wave is 1 (`Scope::ConsoleWave`)
    MaskEq,       // ty: B1;   args[0..1]: Mask -> wave-wide equality (`s_cmp_eq_u64`)
    MaskNe,       // ty: B1;   args[0..1]: Mask -> wave-wide inequality (`s_cmp_lg_u64`)
    MaskPopCount, // ty: U32;  args[0]: Mask -> popcount across console wave (`s_bcnt1_i32_b64/b32`)
    MaskFirstOne, // ty: U32;  args[0]: Mask -> trailing zeros or -1 (`s_ff1_i32_b64/b32`)
    MaskLo,       // ty: U32;  args[0]: Mask -> low 32 bits as data (escapes Mask!)
    MaskHi,       // ty: U32;  args[0]: Mask -> high 32 bits as data (escapes Mask!)

    LaneSelect,    // ty: U32/F32/B1; args[0]: exec_lane B1, args[1]: new_val, args[2]: old_val
    ReadFirstLane, // ty: U32; args[0]: src U32, args[1]: exec Mask -> lowest active lane's value (`Scope::ConsoleWave`)
    ReadLane,      // ty: U32; args[0]: src U32, args[1]: lane U32 -> lane's value (`Scope::ConsoleWave`)
    WriteLane,     // ty: U32; args[0]: old_dst U32, args[1]: scalar U32, args[2]: lane U32 -> updates one lane
    Dpp16,         // ty: Tuple(U32 value, B1 write_ok); args[0]: src0 U32, args[1]: exec Mask; imm:
                   // ctrl|(bc<<9)|(fi<<10)|(rm<<11)|(bm<<15)
    Dpp8,          // ty: U32; args[0]: src0 U32, args[1]: exec Mask; imm: 24-bit dpp8_sel | (fi<<24)
    PermLaneX16,   // ty: U32; args[0]: old_dst U32, args[1]: src0 U32, args[2]: sel_lo U32, args[3]: sel_hi U32; extra:
                   // [exec Mask]; sub: 0=permlanex16, 1=permlane16; imm: opsel(fi|bc)
    DsSwizzle,     // ty: U32; args[0]: src U32, args[1]: exec Mask; imm: ds_offset16
    DsBpermute,    // ty: U32; args[0]: addr U32, args[1]: data U32, args[2]: exec Mask; imm: ds_offset16
    MbcntLo,       // ty: U32; args[0]: mask U32, args[1]: acc U32 (`v_mbcnt_lo_u32_b32`)
    MbcntHi,       // ty: U32; args[0]: mask U32, args[1]: acc U32 (`v_mbcnt_hi_u32_b32`)
    WorkgroupAny,  // ty: B1;  args[0]: cond B1 -> OR across entire workgroup (`Scope::Workgroup`, lockstep latch!)

    // --- Boolean Logic & Generic Select ---
    LNot,   // ty: B1; args[0]: B1
    LAnd,   // ty: B1; args[0..1]: B1
    LOr,    // ty: B1; args[0..1]: B1
    LXor,   // ty: B1; args[0..1]: B1
    Select, // ty: U32/F32/U64/F64/F16/B1; args[0]: B1, args[1]: true_val, args[2]: false_val

    // --- Integer ALU (u1_salu + u2_valu_int) ---
    IAdd,       // ty: U32; args[0..1]: U32
    ISub,       // ty: U32; args[0..1]: U32
    IAddCarry,  // ty: Tuple(U32 sum, B1 carry); args[0..1]: U32; sub: 0=unsigned carry, 1=signed overflow
    ISubBorrow, // ty: Tuple(U32 diff, B1 borrow); args[0..1]: U32; sub: 0=unsigned borrow, 1=signed overflow
    IAddCoCi,   // ty: Tuple(U32 sum, B1 carry); args[0..1]: U32, args[2]: cin B1
    ISubCoCi,   // ty: Tuple(U32 diff, B1 borrow); args[0..1]: U32, args[2]: bin B1
    IMul,       // ty: U32; args[0..1]: U32
    UMulHi,     // ty: U32; args[0..1]: U32
    SMulHi,     // ty: U32; args[0..1]: U32
    IMul24U,    // ty: U32; args[0..1]: U32
    IMul24S,    // ty: U32; args[0..1]: U32
    IMad24U,    // ty: U32; args[0..2]: U32
    IMad24S,    // ty: U32; args[0..2]: U32
    IMad64U32,  // ty: Tuple(U32 lo, U32 hi, B1 carry); args[0]: a U32, args[1]: b U32, args[2]: c_lo U32, args[3]: c_hi
                // U32
    IAnd,       // ty: U32 or U64; args[0..1]: same
    IOr,        // ty: U32 or U64; args[0..1]: same
    IXor,       // ty: U32 or U64; args[0..1]: same
    IXnor,      // ty: U32; args[0..1]: U32
    INot,       // ty: U32 or U64; args[0]: same
    IAndN2,     // ty: U32; args[0..1]: U32 -> a & ~b
    IOrN2,      // ty: U32; args[0..1]: U32 -> a | ~b
    IShl,       // ty: U32; args[0]: val, args[1]: raw shift U32 (writer masks & 31)
    ILShr,      // ty: U32; args[0]: val, args[1]: raw shift U32 (writer masks & 31)
    IAShr,      // ty: U32; args[0]: val, args[1]: raw shift U32 (writer masks & 31)
    IShl64,     // ty: U64; args[0]: U64, args[1]: raw shift U32 (writer masks & 63)
    ILShr64,    // ty: U64; args[0]: U64, args[1]: raw shift U32 (writer masks & 63)
    IBitset0,   // ty: U32; args[0]: old U32, args[1]: bit U32
    IBitset1,   // ty: U32; args[0]: old U32, args[1]: bit U32
    IBfm,       // ty: U32; args[0]: width U32, args[1]: offset U32
    IBfeU,      // ty: U32; args[0]: val, args[1]: off, args[2]: width (off mod 32; width 0 -> 0; width >= 32 -> whole
                // shifted value; lifter masks v_bfe width & 31, s_bfe passes 7-bit width)
    IBfeS,      // ty: U32; args[0]: val, args[1]: off, args[2]: width (off mod 32; width 0 -> 0; width >= 32 -> whole
                // sign-extended shifted value; lifter masks v_bfe width & 31, s_bfe passes 7-bit width)
    IBfi,       // ty: U32; args[0]: mask, args[1]: t, args[2]: f -> (mask & t) | (~mask & f)
    IBfRev,     // ty: U32; args[0]: U32
    IBcnt,      // ty: U32; args[0]: val U32, args[1]: acc U32 -> popcount(val) + acc
    IFF1,       // ty: U32; args[0]: U32 -> FindILsb (or -1)
    IFlbitU,    // ty: U32; args[0]: U32 -> leading zeros (`s_flbit_i32_b32` / `v_ffbh_u32`)
    IFlbitS,    // ty: U32; args[0]: U32 -> leading sign bits (`v_ffbh_i32`)
    IAlignBit,  // ty: U32; args[0]: hi, args[1]: lo, args[2]: shift
    IAlignByte, // ty: U32; args[0]: hi, args[1]: lo, args[2]: byte_shift
    IPerm,      // ty: U32; args[0]: hi, args[1]: lo, args[2]: selector
    IMinU,      // ty: U32; args[0..1]: U32
    IMaxU,      // ty: U32; args[0..1]: U32
    IMinS,      // ty: U32; args[0..1]: U32
    IMaxS,      // ty: U32; args[0..1]: U32
    IMin3U,     // ty: U32; args[0..2]: U32
    IMax3U,     // ty: U32; args[0..2]: U32
    IMed3U,     // ty: U32; args[0..2]: U32
    IMed3S,     // ty: U32; args[0..2]: U32
    IAbsS,      // ty: U32; args[0]: U32
    IAdd3,      // ty: U32; args[0..2]: U32
    ILshlAdd,   // ty: U32; args[0]: a, args[1]: sh, args[2]: c -> (a << (sh&31)) + c
    IAddLshl,   // ty: U32; args[0]: a, args[1]: b, args[2]: sh -> (a + b) << (sh&31)
    ILshlOr,    // ty: U32; args[0]: a, args[1]: sh, args[2]: c -> (a << (sh&31)) | c
    IAndOr,     // ty: U32; args[0]: a, args[1]: b, args[2]: c -> (a & b) | c
    IOr3,       // ty: U32; args[0..2]: U32 -> a | b | c
    IXad,       // ty: U32; args[0..2]: U32 -> (a ^ b) + c
    IAddU16,    // ty: U32; args[0..1]: U32, args[2]: old_dst U32; imm: opsel|clamp|preserve_hi
    ILShr16,    // ty: U32; args[0]: sh U32, args[1]: val U32, args[2]: old_dst U32; imm: opsel|preserve_hi
    PkLShl16,   // ty: U32; args[0]: sh U32, args[1]: val U32; imm: opsel|opsel_hi
    PkLShr16,   // ty: U32; args[0]: sh U32, args[1]: val U32; imm: opsel|opsel_hi
    ICmp,       // ty: B1;  args[0..1]: U32; sub: CmpPred | (is_signed << 4)
    ICmp64,     // ty: B1;  args[0..1]: U64; sub: CmpPred | (is_signed << 4)
    ICmp16,     // ty: B1;  args[0..1]: U32; sub: CmpPred | (is_signed << 4); imm: opsel

    // --- Float32 & Float64 ALU (u3_valu_float + u4_trans) ---
    FAdd,       // ty: F32; args[0..1]: F32
    FSub,       // ty: F32; args[0..1]: F32
    FMul,       // ty: F32; args[0..1]: F32
    FMulLegacy, // ty: F32; args[0..1]: F32 (0 * Inf/NaN = +0.0)
    FFma,       // ty: F32; args[0..2]: F32 (single rounding)
    FMad,       // ty: F32; args[0..2]: F32 (RDNA1 v_mad/v_mac/v_madak)
    FMadLegacy, // ty: F32; args[0..2]: F32 (FMulLegacy + FAdd)
    FMin,       // ty: F32; args[0..1]: F32 (IEEE NMin)
    FMax,       // ty: F32; args[0..1]: F32 (IEEE NMax)
    FMin3,      // ty: F32; args[0..2]: F32
    FMax3,      // ty: F32; args[0..2]: F32
    FMed3,      // ty: F32; args[0..2]: F32
    FClampOrd,  // ty: F32; args[0]: x, args[1]: lo, args[2]: hi (proven finite lo <= hi -> NMin(hi, NMax(x, lo)))
    FOutMod,    // ty: F32; args[0]: F32; sub: omod (1=*2, 2=*4, 3=*0.5; NaN passthrough, -0 -> +0, FTZ)
    FClamp01,   // ty: F32; args[0]: F32 (DX10 clamp [+0.0, 1.0]: NaN, <=0, -0, denorm -> +0.0)
    FAbs,       // ty: F32; args[0]: F32 (IEEE f32 abs: GLSL.std.450 FAbs -> free |Rx| modifier on SM120)
    FNeg,       // ty: F32; args[0]: F32 (IEEE f32 negate: OpFNegate -> free -Rx modifier on SM120)
    FCeil,      // ty: F32; args[0]: F32
    FFloor,     // ty: F32; args[0]: F32
    FTrunc,     // ty: F32; args[0]: F32
    FRndNE,     // ty: F32; args[0]: F32
    FFract,     // ty: F32; args[0]: F32
    FRcp,       // ty: F32; args[0]: F32
    FRcpIflag,  // ty: F32; args[0]: F32
    FRsq,       // ty: F32; args[0]: F32
    FSqrt,      // ty: F32; args[0]: F32
    FSin,       // ty: F32; args[0]: F32 (RDNA turns: sin(2*pi*x))
    FCos,       // ty: F32; args[0]: F32 (RDNA turns: cos(2*pi*x))
    FExp2,      // ty: F32; args[0]: F32
    FLog2,      // ty: F32; args[0]: F32
    FCubeId,    // ty: F32; args[0..2]: F32
    FCubeMa,    // ty: F32; args[0..2]: F32
    FCubeSc,    // ty: F32; args[0..2]: F32
    FCubeTc,    // ty: F32; args[0..2]: F32
    FAdd64,     // ty: F64; args[0..1]: F64
    FCmp,       // ty: B1;  args[0..1]: F32; sub: CmpPred (0..15)
    FClass,     // ty: B1;  args[0]: F32, args[1]: mask U32

    // --- Half-Precision ALU & Conversions (u5_half + u11_float_cmp_cvt) ---
    FFmaMixF32,   // ty: F32; args[0..2]: U32; imm: opsel|opsel_hi|neg|abs
    FFmaMixLoF16, // ty: U32; args[0..2]: U32, args[3]: old_dst U32; imm: opsel|opsel_hi|neg|abs
    FFmaMixHiF16, // ty: U32; args[0..2]: U32, args[3]: old_dst U32; imm: opsel|opsel_hi|neg|abs
    PackF16,      // ty: U32; args[0..1]: U32; imm: opsel|neg|abs
    F16Add,       // ty: U32; args[0..1]: U32, args[2]: old_dst U32; imm: opsel|neg|abs|clamp|preserve_hi
    F16Sub,       // ty: U32; args[0..1]: U32, args[2]: old_dst U32; imm: opsel|neg|abs|clamp|preserve_hi
    F16Mul,       // ty: U32; args[0..1]: U32, args[2]: old_dst U32; imm: opsel|neg|abs|clamp|preserve_hi
    F16Fma, // ty: U32; args[0..2]: U32, args[3]: old_dst U32; imm: opsel|neg|abs|clamp|preserve_hi (opsel bit 2 selects
            // args[2] half; for VOP3 v_fmac_f16 lifter normalizes opsel bit 3 -> bit 2 with neg/abs bit 2 cleared)
    F16Min, // ty: U32; args[0..1]: U32, args[2]: old_dst U32; imm: opsel|neg|abs|clamp|preserve_hi
    F16Max, // ty: U32; args[0..1]: U32, args[2]: old_dst U32; imm: opsel|neg|abs|clamp|preserve_hi
    F16Min3,        // ty: U32; args[0..2]: U32, args[3]: old_dst U32; imm: opsel|neg|abs|clamp|preserve_hi
    F16Max3,        // ty: U32; args[0..2]: U32, args[3]: old_dst U32; imm: opsel|neg|abs|clamp|preserve_hi
    F16Med3,        // ty: U32; args[0..2]: U32, args[3]: old_dst U32; imm: opsel|neg|abs|clamp|preserve_hi
    F16Trunc,       // ty: U32; args[0]: U32, args[1]: old_dst U32; imm: opsel|neg|abs|clamp|preserve_hi
    F16Rcp,         // ty: U32; args[0]: U32, args[1]: old_dst U32; imm: opsel|neg|abs|clamp|preserve_hi
    F16Rsq,         // ty: U32; args[0]: U32, args[1]: old_dst U32; imm: opsel|neg|abs|clamp|preserve_hi
    F16Sqrt,        // ty: U32; args[0]: U32, args[1]: old_dst U32; imm: opsel|neg|abs|clamp|preserve_hi
    F16Exp2,        // ty: U32; args[0]: U32, args[1]: old_dst U32; imm: opsel|neg|abs|clamp|preserve_hi
    F16Sin,         // ty: U32; args[0]: U32, args[1]: old_dst U32; imm: opsel|neg|abs|clamp|preserve_hi
    F16Cos,         // ty: U32; args[0]: U32, args[1]: old_dst U32; imm: opsel|neg|abs|clamp|preserve_hi
    F16Cmp,         // ty: B1;  args[0..1]: U32; sub: CmpPred (0..15); imm: opsel|neg|abs
    PkF16Add,       // ty: U32; args[0..1]: U32; imm: opsel|opsel_hi|neg|neg_hi|clamp
    PkF16Mul,       // ty: U32; args[0..1]: U32; imm: opsel|opsel_hi|neg|neg_hi|clamp
    PkF16Fma,       // ty: U32; args[0..2]: U32; imm: opsel|opsel_hi|neg|neg_hi|clamp
    PkF16Min,       // ty: U32; args[0..1]: U32; imm: opsel|opsel_hi|neg|neg_hi|clamp
    PkF16Max,       // ty: U32; args[0..1]: U32; imm: opsel|opsel_hi|neg|neg_hi|clamp
    CvtF32I32,      // ty: F32; args[0]: U32
    CvtF32U32,      // ty: F32; args[0]: U32
    CvtU32F32,      // ty: U32; args[0]: F32 (clamped [0, 2^32-1], NaN->0)
    CvtI32F32,      // ty: U32; args[0]: F32 (clamped [-2^31, 2^31-1], NaN->0)
    CvtF32F16,      // ty: F32; args[0]: U32 (low/opsel 16-bit half); imm: opsel|neg|abs
    CvtF16F32,      // ty: U32; args[0]: F32, args[1]: old_dst U32; imm: preserve_hi (exact RNE + NaN payload!)
    CvtF16F32NoNaN, // ty: U32; args[0]: F32 (PROVEN non-NaN & in [-65504, 65504]!), args[1]: old_dst U32; imm:
                    // preserve_hi
    CvtF32F64,      // ty: F32; args[0]: F64
    CvtUByteF32,    // ty: F32; args[0]: U32; sub: byte index 0..3
    CvtPkRtzF16F32, // ty: U32; args[0..1]: F32
    CvtPkU8F32,     // ty: U32; args[0]: F32, args[1]: byte_idx U32, args[2]: old U32

    // --- Dynamic VGPR Indexing (movrel) ---
    MovRelRead,  // ty: U32; args[0]: m0 U32, args[1]: v0_fallback U32; extra: [v_base .. v_end-1]; imm: base_vgpr |
                 // (alloc<<16)
    MovRelWrite, // ty: Tuple; args[0]: m0 U32, args[1]: val U32, args[2]: exec B1; extra: [old v_base .. v_end-1]; imm:
                 // base_vgpr | (alloc<<16)

    // --- Scalar Memory & UBO (smem) ---
    SLoad, // ty: Tuple(n U32); args[0]: lo U32, args[1]: hi U32, args[2]: off U32, args[3]: optional exec B1
           // (0 = unconditional; when set, inactive lanes read safe_addr() per 4-word chunk and return 0);
           // sub: n (1..16); imm: glc|dlc|base_kind (code-table reads tagged via IrModule::mem_origins[id].kind == 3)
    SBufferLoad, // ty: Tuple(n U32); args[0..3]: w0..w3 U32, extra: [off U32]; sub: n (1..16); imm: glc|dlc
    UboLoad,     // ty: Tuple(n U32); args[0]: root_arg_lo U32; sub: n (1..16); imm: off | (blk << 32)

    // --- Buffer & Global Memory & Atomics (u6_buffer + u7_atomic) ---
    BufLoad,     // ty: Tuple(n U32); args[0..3]: w0..w3; extra: [vidx, voff, soff, exec_b1]; sub: n; imm:
                 // off|flags(idxen,offen,u16,glc,dlc)
    BufStore,    // ty: Void; args[0..3]: w0..w3; extra: [vidx, voff, soff, exec_b1, data0..n-1]; sub: n; imm: off|flags
    BufLoadFmt,  // ty: Tuple(nregs U32); args[0..3]: w0..w3; extra: [vidx, voff, soff, exec_b1, old_dst0]; sub: want_n
                 // (1..4); imm: off|flags(d16,tbuf_fmt<<32)
    BufStoreFmt, // ty: Void; args[0..3]: w0..w3; extra: [vidx, voff, soff, exec_b1, data0..nregs-1]; sub: want_n; imm:
                 // off|flags(d16)
    GlobalLoad,  // ty: Tuple(n U32); args[0]: vaddr_lo, args[1]: vaddr_hi, args[2]: saddr_lo, args[3]: saddr_hi; extra:
                 // [exec_b1]; sub: n; imm: flat_off|flags(has_saddr,u16,glc,dlc)
    GlobalStore, // ty: Void; args[0..3]: addr pair/saddr; extra: [exec_b1, data0..n-1]; sub: n; imm: flat_off|flags
    BufAtomic, // ty: Tuple(n U32) or Void; args[0..3]: w0..w3; extra: [vidx, voff, soff, exec_b1, data0(,data1)]; sub:
               // AtomicOp; imm: off|flags(glc,idxen,offen)
    GlobalAtomic, // ty: Tuple(n U32) or Void; args[0..3]: addr/saddr; extra: [exec_b1, data0(,data1)]; sub: AtomicOp;
                  // imm: flat_off|flags(has_saddr,glc)

    // --- Local Data Share (u10_lds; R4 exact byte width on EVERY op!) ---
    LdsRead,   // ty: Tuple(n U32) or U32; args[0]: addr U32, args[1]: exec B1, args[2]: old_dst (for d16_hi); sub:
               // byte_width (1,2,4,8); imm: byte_offset | (d16_hi<<32)
    LdsWrite,  // ty: Void; args[0]: addr U32, args[1]: data0 U32, args[2]: data1_or_0 U32, args[3]: exec B1; sub:
               // byte_width (1,2,4,8); imm: byte_offset | (d16_hi<<32)
    LdsAtomic, // ty: U32 or Void; args[0]: addr U32, args[1]: data0 U32, args[2]: data1_or_0 U32, args[3]: exec B1;
               // sub: AtomicOp; imm: byte_offset | (rtn<<32) | (byte_width<<40)

    // --- Images & Ray Intersection (u8_image_sample + u9_image + bvh) ---
    ImgSample, // ty: Tuple(nregs U32); args[0]: exec B1; extra: [addr0..na-1, rsrc0..nr-1, samp0..3, old_last]; sub:
               // ImgSampleKind; imm: packed ImgMeta
    ImgLoad,   // ty: Tuple(nregs U32); args[0]: exec B1; extra: [addr0..na-1, rsrc0..nr-1, old_last]; sub: 0=load,
               // 1=load_mip; imm: packed ImgMeta
    ImgStore,  // ty: Void; args[0]: exec B1; extra: [addr0..na-1, rsrc0..nr-1, data0..nd-1]; imm: packed ImgMeta
    ImgGetResinfo, // ty: Tuple(nregs U32); args[0]: exec B1, args[1]: mip U32; extra: [rsrc0..nr-1, old0..nregs-1];
                   // imm: packed ImgMeta (when IF_R128 is set, nr may be 6 to include rsrc4..5 for array/mip queries)
    ImgAtomic, // ty: Tuple(nregs U32) or Void; args[0]: exec B1; extra: [addr0..na-1, rsrc0..nr-1, data0(,data1)]; sub:
               // AtomicOp; imm: packed ImgMeta
    BvhIntersect,    // ty: Tuple(4 U32); args[0]: exec B1; extra: [addr0..na-1, rsrc0..3]; sub: 0=bvh, 1=bvh64; imm:
                     // packed ImgMeta
    RayQuery,        // ty: Tuple(2 or 10 U32: hit_flag, hit_t_bits [, bary_u, bary_v, front_word, custom_id,
                     //     sbt_offset, inst_id, geom_id, prim_id]); args[0]: exec B1, args[1..2]: tlas_lo/hi U32,
                     //     args[3]: cull_mask U32; extra: [ox, oy, oz, dx, dy, dz, tmin, tmax] (all F32); imm: flags
    RayQueryInit,    // ty: B1 (do_trace); sub: rq_slot; args[0]: exec B1, args[1..2]: tlas_lo/hi U32,
                     //     args[3]: cull_mask U32; extra: [ox, oy, oz, dx, dy, dz, tmin, tmax] (all F32); imm: flags
    RayQueryProceed, // ty: B1 (has_candidate); sub: rq_slot; args[0]: active B1, args[1]: rq_init B1
    RayQueryConfirm, // ty: Void; sub: rq_slot; imm: bit0=terminate; args[0]: confirm_cond B1, args[1]: rq_init B1
    RayQueryInfo,    // ty: Tuple(10 U32); sub: rq_slot; imm: bit0=committed; args[0]: active B1, args[1]: rq_init B1,
                     //     args[2]: tmax F32

    // --- Interpolation & Export (interp + exports) ---
    InterpP1,      // ty: F32; args[0]: i F32; imm: attr | (chan << 8)
    InterpP2,      // ty: F32; args[0]: p1 F32, args[1]: j F32; imm: attr | (chan << 8)
    InterpMov,     // ty: F32; imm: attr | (chan << 8) | (param << 16)
    InterpP1llF16, // ty: F32; args[0]: i F32 (from VOP3 src1); imm: attr | (chan << 8) | (high << 16)
    InterpP2F16,   // ty: U32; args[0]: p1 F32 (from VOP3 src2), args[1]: j F32 (from VOP3 src1), args[2]: old_dst U32;
                   // imm: attr | (chan << 8) | (high << 16); fp_mode: MODE[3:2]
    InterpAttr,    // ty: F32; fused plain perspective attribute load: imm: attr | (chan << 8)
    Export, // ty: Void; args[0..3]: v0..v3 U32 (when exp_compr(imm): args[0]=exp_src(0) for ch0/1, args[2]=exp_src(1)
            // for ch2/3, args[1]=args[3]=0); extra: [exec B1]; imm: tgt | (en<<8) | (compr<<12) | (done<<13) | (vm<<14)

    // === Dialect::Low: what the target does, never how SPIR-V spells it (`is_low`; lower.h, spv_serialize.h) ===
    // A lowering pass replaces a family's machine-semantic ops above with these plus ordinary scalar ops (IAdd, ICmp,
    // Select, LAnd ...), so bounds tests, address selects and predicates are instructions every later pass can see.
    // An effect's `pred` (0 = always) says in which invocations it happens; where it does not, a result is 0.
    LowTuple,      // ty: Tuple; args[0..nresults-1]: the elements (nresults <= 4). Names a tuple of values; no code
    LowAssume,     // ty: Void; args[0]: B1 that is true in every invocation reaching this instruction
    LowLdsInside,  // ty: B1; args[0]: byte address a; sub: bytes -> whether [a, a + sub) lies inside the share
    LowLdsLoad,    // ty: U32 (sub 2: the halfword at a >> 1, zero-extended; sub 4: the dword at a >> 2) or
                   // Tuple(2 U32) (sub 8: the dwords at a >> 2 and after it); args[0]: byte address a, inside the share
    LowLdsStore,   // ty: Void; args[0]: byte address a (as LowLdsLoad), args[1]: d0, args[2]: d1 (sub 8, else 0),
                   // args[3]: pred B1; sub: bytes (2, 4, 8). sub 2 stores d0's low half; its dword's other half may be
                   // another invocation's to store at the same time
    LowLdsAtomic,  // ty: U32 (the old value) or Void; args[0]: byte address a (dword a >> 2), args[1]: d0, args[2]: d1
                   // (CmpSwap: d0 the comparand, d1 the value stored), args[3]: pred B1; sub: AtomicOp
    LowAddr48,     // ty: U64; args[0]: U64 a; imm: a signed 32-bit offset k -> a + k with bits 63:48 made copies of
                   // bit 47: a canonical 48-bit address (Addr48SignExt is the same of a pair of words)
    LowAddrAdd,    // ty: U64; args[0]: U64 a, args[1]: U32 w or 0; imm[31:0]: a constant -> a + w (zero-extended) +
                   // the constant, with kLowAddrAlign4 its low two bits cleared (a scalar load reads whole dwords)
    LowHeapBase,   // ty: U64; sub: 0 the resource heap, 1 the sampler heap -> the heap's device address: a 32-bit
                   // table or heap pointer of the root data is an offset from it
    LowCodeLoad,   // ty: Tuple(n U32); args[0]: a game address that lies in the program's own words (the origin
                   // pass's proof); sub: n; imm: kLowMemShort -> those words (zero past them), never memory
    LowMemLoad,    // ty: Tuple(n U32); args[0]: device address d (U64); args[1]: pred (B1); args[2]: with
                   // kLowMemCode the game address, else 0. sub: n (1..4, to 16 with kLowMemInPlace or kLowMemScalar).
                   // Reads n dwords at d when pred holds (kLowMemShort reads a zero-extended halfword at d + 4k).
                   // When pred is false, memory contributes zero for kLowMemScalar, unspecified values otherwise.
                   // kLowMemCode returns the program's own words for addresses inside its code.
    LowMemStore,   // ty: Void; args[0]: device address d, args[1]: pred; extra: the n dwords; sub: n (1..4); imm:
                   // kLowMem* -> stored at d where pred holds
    LowMemAtomic,  // ty: Tuple(1 U32: the old value) or Void; args[0]: device address d, args[1]: pred, args[2]: d0,
                   // args[3]: d1 (0 unless the op takes two); sub: AtomicOp; imm: kLowMem* -> the atomic on the dword
                   // at d where pred holds (the old value is 0 elsewhere)
    LowRootWord,   // ty: U32; the word of uniform block imm[7:0] at byte offset imm[39:8] (plus the low six bits of
                   // the root argument args[0] where it names one): a word of the root data read from a block
                   // (mem_base.h, RootWord::Ubo), the same for a whole draw or dispatch
    LowDescExtent, // ty: B1; args[0]: a buffer descriptor's word 2 (its record count), args[1]: its word 1 (whose
                   // bits 29:16 are the stride, 0 counted as 1), or 0 where the host gave the stride: imm[47:32];
                   // imm[31:0]: a byte count -> whether count * stride reaches it: every access below that offset
                   // is inside the buffer
    LowDescDecode, // ty: Tuple(4: the limit's low and high words U32, whether the high word is not zero B1, whether
                   // the base is a multiple of 4 B1 or nothing); args[0..2]: a buffer descriptor's words 0..2; imm:
                   // kLowDecode* -> the descriptor decoded once (limit = count * stride in 64 bits, the stride bits
                   // 29:16 of word 1 with 0 counted as 1) for the scalar-buffer loads that take the elements as
                   // operands (kLowTailDecode)
    LowDescFmt,    // ty: U64; args[0]: a buffer descriptor's word 3 -> its format record's decode (kind, element size,
                   // component count and widths of the format in bits 18:12, as one word), made once for the
                   // formatted accesses that take it as an operand (kLowTailFmt)
    LowGuardedLoad, // ty: Tuple(n U32); args[0]: a buffer descriptor's base (U64), args[1]: its entry guard (B1),
                    // args[2]: the guard's dword tier (B1) or 0; extra: the descriptor's words 1 and 2; sub: n
                    // (2..16); imm: kLowGuarded* -> the n dwords at the offset past the base, 0 for each that lies
                    // past the descriptor's limit (count * stride of words 2 and 1). Where the guard holds, every
                    // dword is inside and the base is a multiple of the guard's alignment, so the target may read
                    // them in place through wide aligned forms; where the tier holds, in place by dwords
    LowBufAddr,     // ty: Tuple(3: the access's address U64, the bytes inside the buffer from it on U32, whether
                    // its first bytes are inside B1); args[0..3]: a buffer descriptor's words (stride w1 29:16,
                    // record count w2, bounds mode w3 29:28); extra: the index, the offset, the second offset, the
                    // access's exec (B1; where it is off the record count counts 0), the descriptor's base (U64),
                    // then optionally a LowRangeFind's three elements, then with kLowBufOkDyn a byte count (U32);
                    // imm: the access's own (its constant offset); sub: kLowBuf* -> base + index * stride + the
                    // offsets (moved by the range where there is one), and the access's bounds by the
                    // descriptor's mode: within the record (0), index under the count (1), count not zero (2),
                    // offset under the byte count (3). Element 1 is made with kLowBufRem; element 2 says whether
                    // the first sub[6:1] bytes are inside, or with kLowBufOkDyn as many as the last operand says
    LowBufLoad,     // ty: Tuple(n U32); args[0]: an address (U64, a LowBufAddr's), args[1]: the bytes inside from
                    // it on (U32) or 0, args[2]: whether the first dword or halfword is inside (B1) or 0, args[3]:
                    // exec (B1); extra: the descriptor's word 0, then with kLowBufAccRanged a LowRangeFind's
                    // three elements; sub: n (1..4); imm: kLowBufLoad* -> the n dwords at the address (or one
                    // halfword), each 0 where it lies past the bytes inside. The address is resolved through the
                    // range, or the split-span test, here
    LowFmtField,    // ty: U32; args[0]: a format record's decode (a LowDescFmt's); imm: shift (7:0) and mask
                    // (39:8) -> that field of it (element size 55 / 0x1f, kind 52 / 7, component count 60 / 7,
                    // first component's width 7 / 63)
    LowBufLoadFmt,  // ty: Tuple(n U32); args[0]: an address (a LowBufAddr's), args[1]: whether the element is
                    // inside the buffer (B1) or 0 where that is known, args[2]: the decode of the format record
                    // (U64), or 0 where the format is known (kLowBufFmtKnown), args[3]: exec (B1); extra: the
                    // descriptor's words 0 and 3, then the element size (U32) of a format that is not known, or
                    // for one 16-bit channel the word it is merged into, or 0; then with kLowBufAccRanged a
                    // LowRangeFind's three elements; sub: the channels read (1..4); imm: kLowBufAcc* and
                    // kLowBufFmt* -> the element at the address decoded by its format into the channels word 3
                    // selects, 0 where the element is not inside
    LowBufStore,    // ty: Void; args[0]: an address (a LowBufAddr's), args[1]: the bytes inside from it on or 0,
                    // args[2]: whether the first dword or halfword is inside or 0; extra: the descriptor's word 0,
                    // the n dwords, then with kLowBufAccRanged a LowRangeFind's three elements; sub: n (1..4);
                    // imm: kLowBufAcc* -> the dwords inside the buffer are stored at the address (a halfword
                    // with kLowBufAccShort); with kLowBufAccPred only where args[3], the access's exec (B1),
                    // holds
    LowBufAtomic,   // ty: Tuple(1 U32: the old value) or Void; args[0]: an address (a LowBufAddr's), args[1]:
                    // whether its dword is inside (B1), args[2]: d0, args[3]: d1 or 0; extra: nothing, or a
                    // LowRangeFind's three elements; sub: AtomicOp; imm: kLowBufAcc* -> the atomic on the dword at
                    // the address where it is inside and the address a multiple of 4 (the old value is 0
                    // elsewhere); with kLowBufAccPred only where the access's exec holds, which is then the
                    // operand after the range (B1)
    LowLimitLoad,   // ty: Tuple(n U32); args[0]: a buffer descriptor's base (U64), args[1]: the load's byte offset
                    // (U32, a constant where it is known; its low two bits are dropped), args[2]: the descriptor's
                    // word 0; extra: the limit's low and high words (U32), whether the high word is not zero (B1),
                    // whether the base is a multiple of 4 (B1) or 0, the most the offset can be (a constant), then
                    // with kLowLimitRanged a LowRangeFind's three elements; sub: n (1..16); imm: kLowLimit* -> the
                    // n dwords at the offset past the base, each 0 where its end lies past the limit
    LowBlockLoad,   // ty: Tuple(n U32); args[0]: a root argument or 0; sub: n (1..16); imm: block (63:32) and byte
                    // offset (31:0) -> the n words of that uniform block of the root data from the offset on (plus
                    // the low six bits of args[0], for the three table blocks): a UboLoad in a native shell, where
                    // nothing of it is left to decide
    // An access through a native binding of its descriptor (desc_plan.h: the slot planners'), which serves it
    // whole: no address is formed. Each keeps the operands of the access it was, and names the binding in imm.
    LowCbvLoad,   // ty: Tuple(n U32); args[0..3]: w0..w3, extra: [off U32]; sub: n (1..16); imm: the uniform
                  // block's bytes (31:0) and kLowNativeSlotShift -> the n dwords at the offset in that block (past
                  // its first word by the base's low bits where the base is not known aligned to the binding's),
                  // each 0 where its end lies past the block
    LowSsboLoad,  // ty: Tuple(n U32); a SBufferLoad's operands (args[0..3]: w0..w3, extra: [off U32]; sub: n
                  // 1..16), or with kLowSsboRecords a BufLoad's (extra: [bidx, voff, so, exec]; sub: n 1..4; imm:
                  // its own below bit 48); imm: kLowNativeSlotShift, kLowSsbo* -> the n dwords at the access's
                  // place in that storage block, each 0 where it lies outside the descriptor's extent
    LowSsboStore, // ty: Void; a BufStore's operands (args[0..3]: w0..w3, extra: [bidx, voff, so, exec, v0..];
                  // sub: n 1..4; imm: its own below bit 48); imm: kLowNativeSlotShift, kLowSsbo* -> the n dwords
                  // written at the access's place in that storage block where the lane's exec holds, each where
                  // it lies inside the descriptor's extent
    LowWitness,   // ty: Tuple(6: the native binding's index U32, its element count U32, whether the host named one
                  // B1, the descriptor's stride U32, whether it is raw bytes B1 (stride 0, bounds mode 3), whether
                  // it is whole records B1 (stride a multiple of 4, bounds mode 0)), or for a texel buffer
                  // Tuple(5: index, count, named, its format's numeric class U32, and the four channels an element
                  // outside it reads: one value of four dwords no Extract names, which LowTexelLoad reads);
                  // args[0..3]: the descriptor's words; imm: the view kind asked for (native_buf::ViewKind: a
                  // storage block or a texel buffer, read-only or read-write) -> the host's witness table
                  // searched for the descriptor (desc_plan.h,
                  // NativeSlotPlan): made once at the head of the body, and read by the accesses through that
                  // descriptor, each of which reads the native binding where one was named (a LowIf)
    // A selection inside a block: the instructions from a LowIf to its LowElse run where the condition holds, those
    // from the LowElse to the LowEndIf where it does not, and the block goes on after the LowEndIf. A value made in
    // an arm is read in that arm only; LowMerge, right after the LowEndIf, names one from each arm and is the one
    // that was made. Selections nest. An access with two ways (a witnessed binding, an exec that may be off) is
    // ordinary instructions in each arm, with nothing of the way not taken computed (lower.h).
    LowIf,        // ty: Void; args[0]: the condition (B1); sub: 1 where LowMerges follow its LowEndIf; imm:
                  // kLowIfExec -> the condition is a lane's exec (or 0: always), held as a side effect's guard is
                  // (with the loop guard where the module has one), and the selection has no LowElse
    LowElse,      // ty: Void
    LowEndIf,     // ty: Void
    LowMerge,     // ty: Tuple(n U32) with sub n, or a scalar; args[0]: the value of the arm before the LowElse,
                  // args[1]: the other arm's
    LowWitUse,    // ty: Tuple(3: whether the access reads the witnessed binding B1, whether as raw bytes B1, its
                  // raw byte offset U64); args[0]: the access's byte offset (a constant where it is known),
                  // args[1]: its second offset, args[2]: whether the host named a binding (B1), args[3]: the
                  // descriptor's stride; extra: [whether it is raw bytes B1, whether whole records B1] (a
                  // LowWitness's elements); sub: the dwords accessed; imm: kLowWit*
    LowSlotLoad,  // ty: Tuple(n U32); sub: n. The dwords of a witnessed binding. args[0]: the binding's index,
                  // args[1]: its element count; args[2]: the first dword's index (a scalar-buffer load's byte
                  // offset over 4), or with kLowSlotRecords args[2..3]: a LowWitUse's raw-bytes bit and raw
                  // offset and extra: [the record index, the byte offset, the stride, the lane's exec or 0];
                  // imm: kLowSlot* -> each dword, 0 past the binding's elements
    LowSlotStore, // ty: Void; sub: n. args[0]: the binding's index, args[1..2]: a LowWitUse's raw-bytes bit and
                  // raw offset; extra: [the record index, the byte offset, the stride, v0..]; imm: kLowSlot* ->
                  // the dwords written to a read-write witnessed binding
    // A formatted access (BufLoadFmt, BufStoreFmt) by the way it goes. One whose format is not known and is read
    // where it stands is LowBufAddr + LowBufLoadFmt (above); the others:
    LowFmtLoadFn,     // ty: Tuple(n U32); sub: n. The general formatted load function. args[0..3]: the descriptor's
                      // words, the record count as a lane that is off reads it (0); extra: [the index, the byte
                      // offset, the second offset, the format record's decode (U64; 0: word 3 is a constant, and so
                      // is its record), the lane's exec, then with kLowFmtOld the destination's old value, then
                      // with kLowFmtRanged a LowRangeFind's three elements]; imm: kLowFmt*
    LowFmtStoreFn,    // ty: Void. The general formatted store function: as LowFmtLoadFn, with the four channels
                      // after the exec (the store itself stands under its exec's LowIf)
    LowFmtLoadConst,  // ty: Tuple(n U32); sub: n. A formatted load of a known format: the access's operands as it had
                      // them (args[0..3]: w0..w3, extra: [index, offset, second offset, exec]) then [the
                      // descriptor's base (U64) or 0 where the format has no element, with kLowFmtOld the
                      // destination's old value, with kLowFmtRanged a range's three elements, with
                      // kLowBufAddrCounted the record count as a lane that is off reads it]; imm: the access's own
                      // (31:0), the format (kLowFmtConstShift), kLowFmt*
    LowFmtStoreConst, // ty: Void. A formatted store of a known format: as LowFmtLoadConst, with the four channels
                      // after the base
    LowTexelLoad,     // ty: Tuple(n U32); sub: n. An element of a witnessed texel binding. args[0]: the binding's
                      // index, args[1]: its element count, args[2]: its format's numeric class, args[3]: the
                      // element's index; extra: [the lane's exec or 0, the LowWitness (whose last element is what
                      // an element outside the binding reads)]; imm: kLowTexelStorage
    LowTexelStore,    // ty: Void. args[0]: the binding's index, args[1]: the numeric class, args[2]: the element's
                      // index; extra: [the four channels]
    LowImgClass,      // ty: U32; args[0]: an image descriptor's word 1 -> the numeric class of its format: 0 float,
                      // 1 signed, 2 unsigned (lower_img.cpp)
    LowImgClassIs,    // ty: B1; args[0]: an image descriptor's word 1 -> whether its format's numeric class is the
                      // class imm[1:0], where the word is known to have one of two: computed as the rest of imm
                      // says (spv_image_class.h, ClassIsForm: one bit of the word, or one class's test)
    LowImgCoord,      // ty: Tuple(3: opaque SPIR-V {coord, sample, lod}); args[0..na-1]: raw integer addr dwords;
                      // sub: na (1..4); imm: kLowImgCoord* (dim, mip, a16, zero_sample)
    LowImgLoad,       // ty: U32x4 (!d16 && ncomp == 4) or Tuple(nresults U32); args[0]: LowImgCoord, args[1]: index,
                      // args[2]: old_last (if keep_odd, else 0); sub: ndst; flags: IF_NonUniform/IF_Glc/IF_Dlc;
                      // imm: kLowImgLoad* (dim, dmask, cls, storage, d16, mip)
    LowImgUnpack4,    // ty: Tuple(nresults U32); args[0]: U32x4 -> extracts channels 0..3 (padding extra with 0)
    LowImgStore,      // ty: Void; args[0]: LowImgCoord, args[1]: index; extra: data[0..nd-1];
                      // flags: IF_NonUniform/IF_Glc/IF_Dlc; imm: kLowImgStore* (dim, dmask, cls)
    LowImgAtomic,     // ty: Tuple(1 or 2 U32) or Void; sub: AtomicOp; args[0]: LowImgCoord, args[1]: index,
                      // args[2]: val0, args[3]: val1 (cmp/wide); flags: IF_NonUniform/IF_Glc/IF_Dlc;
                      // imm: kLowImgAtomic* (dim, is_sint, wide)
    LowImgResinfo,    // ty: Tuple(nresults U32); args[0]: mip, args[1..3]: w1..w3; extra: [w4, w5, old_0..];
                      // imm: kLowImgResinfo* (dim, dmask, null_fmt_enc, tmask)
    LowImgSampler,    // ty: U32; args[0..3]: samp[0..3] (or 0 if pure literal); extra: [exec] if loaded && !exec_all;
                      // imm: index into IrModule::low_samplers -> resolved sampler index
    LowImgSamplePrep, // ty: Tuple(1: opaque SPIR-V sample operand bundle, incl. quad_grads and cube projection);
                      // sub: ImgSampleKind; extra: raw addr dwords [0..na-1]; imm: kLowImgPrep* (dim, a16, qd_imp)
    LowImgQuadAny,    // ty: B1; args[0]: exec (B1) -> QuadAny(exec) for native pixel implicit-LOD sample guard
    LowImgQuadActive, // ty: U32; args[0]: exec (B1), args[1]: val (U32) -> propagates an active lane's value across
                      // the 2x2 quad (0 if no lane is active) so inactive helper lanes in native implicit-LOD samples
                      // never index descriptor heaps or cube-array flags with uninitialized/reused VGPR bits
    LowImgSample,     // ty: Tuple(nresults U32); sub: ImgSampleKind; args[0]: LowImgSamplePrep, args[1]: index,
                      // args[2]: sidx (LowImgSampler), args[3]: old_last (if keep_odd, else 0);
                      // extra: [samp_w1, samp_w2] if qd_imp && get_lod; flags: IF_NonUniform;
                      // imm: kLowImgSample* (dim, dmask, arrayed, d16, native_imp, qd_imp, const_off[0..2])
    LowImgGather,     // ty: U32x4 (!sp.l && !d16) or Tuple(nresults U32); sub: ImgSampleKind;
                      // args[0]: LowImgSamplePrep, args[1]: index, args[2]: sidx, args[3]: samp_w0 (if sp.l, else 0);
                      // flags: IF_NonUniform; imm: kLowImgGather* (dim, dmask, cls, arrayed, d16)

    Count
};

// The Low dialect's ops (above). A module holds both dialects while families move: `IrModule::low_families` names the
// families already lowered, whose machine-semantic ops verify_ir() then refuses.
inline constexpr bool is_low(Op op) {
    return op >= Op::LowTuple && op < Op::Count;
}

// One bit per op family lowered into the Low dialect (lower.h lowers all three unconditionally for emission;
// IrModule::low_families records which families were lowered for verify_ir() and diagnostic inspection).
enum LowFamily : uint32_t {
    Low_Lds = 1u << 0, // LdsRead / LdsWrite / LdsAtomic -> LowLds*
    // SLoad, SBufferLoad, Buf*: their range lookups -> LowRangeFind (kLowTailRange). Global*: -> LowDevAddr,
    // LowMemLoad / LowMemStore / LowMemAtomic, LowCodeLoad
    Low_Buf = 1u << 1,
    // The image accesses: numeric classes, class tests, and LowImg* ops
    Low_Img = 1u << 2,
};

// LowMemLoad / LowMemStore / LowMemAtomic / LowCodeLoad: imm.
inline constexpr uint64_t kLowMemAlignLog2 = 0x3f;   // the device address is proven a multiple of 1 << this
inline constexpr uint64_t kLowMemShort = 1u << 8;    // a load of one halfword per element (global_load_ushort)
inline constexpr uint64_t kLowMemCoherent = 1u << 9; // glc / dlc: ordered against other workgroups' accesses
inline constexpr uint64_t kLowMemGlobal = 1u << 11;  // a store to global memory (Description::has_global_store)
inline constexpr uint64_t kLowMemCode = 1u << 12;    // LowMemLoad: args[2] and the code-table rule above
// LowMemLoad: a scalar-buffer load the host's facts hold in its buffer whole (desc_plan.h, SbufUse::direct). What
// is proven of d is then a residue: d less imm[19:16] is a multiple of 1 << kLowMemAlignLog2 (the descriptor's base
// is, and the load is that many bytes past a multiple of 16 from it), which says which runs of dwords one wide
// aligned load may read. A dword no instruction reads is 0 and is not loaded.
inline constexpr uint64_t kLowMemInPlace = 1u << 13;
// LowMemLoad / LowCodeLoad: a scalar load (s_load_dword*): n up to 16, read as dwords aligned to 4, and where it
// may read the program's own words (kLowMemCode, or LowCodeLoad) an address in the console's filler after them
// reads the filler.
inline constexpr uint64_t kLowMemScalar = 1u << 14;
inline constexpr uint64_t kLowMemReadOnly = 1u << 15; // proven non-aliasing read-only PSB load (Block + NonWritable)
inline constexpr unsigned kLowMemResidueShift = 16;
// LowAddrAdd.
inline constexpr uint64_t kLowAddrAlign4 = 1ull << 32;

// LowGuardedLoad: imm[31:0] is the load's byte offset, a multiple of 4.
inline constexpr unsigned kLowGuardedAlignShift = 32; // bits 39:32: the alignment the guard holds for (4, 8 or 16)
inline constexpr uint64_t kLowGuardedReadOnly = 1ull << 41; // proven non-aliasing read-only PSB load

// LowBufAddr: sub.
inline constexpr uint8_t kLowBufRem = 1u << 0;   // element 1 is made
inline constexpr unsigned kLowBufOkShift = 1;    // bits 6:1: element 2 is made, of this many bytes (0: not made)
inline constexpr uint8_t kLowBufOkDyn = 1u << 7; // element 2 is made, of as many bytes as the last operand says
// LowBufAddr: imm, above the access's own bits (its constant offset 31:0, a format of its own 39:32).
inline constexpr uint64_t kLowBufAddrOwnFmt = 1ull << 62;  // element 2 is made, of one element of the format in
                                                           // imm[39:32] (false for a format without a size)
inline constexpr uint64_t kLowBufAddrRaw = 1ull << 63;     // nothing is taken as known of the operands (an access
                                                           // the host gave no facts for is written that way)
inline constexpr uint64_t kLowBufAddrCounted = 1ull << 61; // the last operand is the record count as the bounds
                                                           // read it: 0 for a lane that is off (a Select made
                                                           // ahead of the address, which then makes none). Also
                                                           // of LowFmtLoadConst and LowFmtStoreConst.
// LowBufLoad, LowBufStore, LowBufAtomic: what was decided of the access before it is written.
inline constexpr uint64_t kLowBufAccShort = 1u << 0;       // one halfword
inline constexpr unsigned kLowBufAccFirstShift = 1;        // bits 2:1: the first dword is inside: 1, 0, 3 not known
inline constexpr unsigned kLowBufAccAllShift = 3;          // bits 4:3: all of it is: likewise
inline constexpr uint64_t kLowBufAccOffAligned = 1u << 5;  // the address's offset from the base is a multiple of 4
inline constexpr uint64_t kLowBufAccCoherent = 1u << 7;    // glc / dlc
inline constexpr uint64_t kLowBufAccPred = 1ull << 40;     // (a store, an atomic) only where its exec holds: the
                                                           // access is args[3] (store) or the last operand's
inline constexpr uint64_t kLowBufAccFactAligned = 1u << 9; // (an atomic) the host's facts make it a multiple of 4
inline constexpr unsigned kLowBufAccAlignShift = 10;       // bits 15:10: the address is a multiple of 1 << this

// LowBufLoadFmt: with the kLowBufAcc* that say what is known of its address.
inline constexpr uint64_t kLowBufFmtKnown = 1u << 16; // the format is known: bits 23:17
inline constexpr unsigned kLowBufFmtShift = 17;
inline constexpr unsigned kLowBufFmtInsideShift = 24;    // bits 25:24: its element is inside: 1, 0, 3 not known
inline constexpr uint64_t kLowBufFmtD16 = 1u << 26;      // 16-bit channels
inline constexpr uint64_t kLowBufFmtSelKnown = 1u << 27; // word 3's channel selects are known: bits 39:28
inline constexpr unsigned kLowBufFmtSelShift = 28;
inline constexpr uint64_t kLowBufFmtOwn = 1ull << 41;      // the known format is the instruction's own: the element's
                                                           // components in order, 0 where the descriptor's format is 0
inline constexpr uint64_t kLowBufAccReadOnly = 1ull << 42; // proven non-aliasing read-only PSB load

// LowLimitLoad: what was decided of the load before it is written.
inline constexpr uint64_t kLowLimitHeld = 1u << 0;     // the host's facts hold the whole load within the limit
inline constexpr uint64_t kLowLimitConst = 1u << 1;    // the limit's words are constants: the test folds
inline constexpr uint64_t kLowLimitHiZero = 1u << 2;   // the limit's high word is known zero
inline constexpr uint64_t kLowLimitAligned = 1u << 3;  // the base is known a multiple of 4
inline constexpr uint64_t kLowLimitCoherent = 1u << 4; // glc / dlc
inline constexpr uint64_t kLowLimitReadOnly = 1u << 7; // proven non-aliasing read-only PSB load

// LowCbvLoad / LowSsboLoad / LowSsboStore: the native binding, above what the access's own imm holds.
inline constexpr unsigned kLowNativeSlotShift = 48;          // the binding's slot (8 bits)
inline constexpr uint64_t kLowSsboReadOnly = 1ull << 56;     // the block is declared NonWritable
inline constexpr uint64_t kLowSsboStrideAlign4 = 1ull << 57; // the host holds the stride a multiple of 4
inline constexpr uint64_t kLowSsboRecords = 1ull << 58;      // LowSsboLoad: a BufLoad's operands

// LowFmtLoadFn / LowFmtStoreFn / LowFmtLoadConst / LowFmtStoreConst: imm, above the access's own bits (40:0) for
// the two that keep them.
inline constexpr uint64_t kLowFmtReadOnly = 1ull << 46; // proven non-aliasing read-only PSB load
inline constexpr uint64_t kLowFmtCoherent = 1ull << 47; // glc / dlc
inline constexpr uint64_t kLowFmtD16 = 1ull << 48;      // 16-bit channels
inline constexpr uint64_t kLowFmtOld = 1ull << 51;      // a load of one 16-bit channel: the destination's old value
                                                        // is an operand (its high half is kept)
inline constexpr unsigned kLowFmtConstShift = 52;       // LowFmt*Const: the format (7 bits)
// LowTexelLoad.
inline constexpr uint64_t kLowTexelStorage = 1u << 0; // the binding is a storage texel buffer (read-write)
// LowIf.
inline constexpr uint64_t kLowIfExec = 1u << 0;
inline constexpr uint64_t kLowIfFlat = 1u << 1;    // finish_side: no trampoline block on a flat arm
inline constexpr uint64_t kLowIfOneArm = 1u << 2;  // 1-arm selection (no LowElse); with sub=1 merges against zero
inline constexpr uint64_t kLowIfSwitch3 = 1u << 3; // 3-way OpSwitch on U32 args[0] (two LowElse); cases in bits 13:8
inline constexpr unsigned kLowIfCase0Shift = 8;
inline constexpr unsigned kLowIfCase1Shift = 10;
inline constexpr unsigned kLowIfCase2Shift = 12;

// LowImgCoord: imm.
inline constexpr uint64_t kLowImgCoordMip = 1u << 3;
inline constexpr uint64_t kLowImgCoordA16 = 1u << 4;
inline constexpr uint64_t kLowImgCoordZeroSample = 1u << 5; // atomic non-MSAA: sample = i32(0)

// LowImgLoad / LowImgStore / LowImgGather: imm.
inline constexpr unsigned kLowImgDmaskShift = 3; // 4 bits (6:3)
inline constexpr unsigned kLowImgClsShift = 7;   // 2 bits (8:7): 0 float, 1 sint, 2 uint
inline constexpr uint64_t kLowImgLoadStorage = 1u << 9;
inline constexpr uint64_t kLowImgLoadD16 = 1u << 10;
inline constexpr uint64_t kLowImgLoadMip = 1u << 11;
inline constexpr uint64_t kLowImgGatherArrayed = 1u << 9;
inline constexpr uint64_t kLowImgGatherD16 = 1u << 10;

// LowImgAtomic: imm.
inline constexpr uint64_t kLowImgAtomicSint = 1u << 3;
inline constexpr uint64_t kLowImgAtomicWide = 1u << 4;

// LowImgResinfo: imm.
inline constexpr unsigned kLowImgResNullShift = 7;   // 2 bits (8:7): 0=dyn (-1), 1=false (0), 2=true (1)
inline constexpr unsigned kLowImgResTmaskShift = 16; // 16 bits (31:16): reachable T# TYPE mask

// LowImgSamplePrep: imm.
inline constexpr uint64_t kLowImgPrepA16 = 1u << 3;
inline constexpr uint64_t kLowImgPrepQdImp = 1u << 4;

// LowImgSample: imm.
inline constexpr uint64_t kLowImgSampleArrayed = 1u << 7;
inline constexpr uint64_t kLowImgSampleD16 = 1u << 8;
inline constexpr uint64_t kLowImgSampleNativeImp = 1u << 9;
inline constexpr uint64_t kLowImgSampleQdImp = 1u << 10;
inline constexpr unsigned kLowImgSampleOffXShift = 16; // signed 8-bit const_off[0]
inline constexpr unsigned kLowImgSampleOffYShift = 24; // signed 8-bit const_off[1]
inline constexpr unsigned kLowImgSampleOffZShift = 32; // signed 8-bit const_off[2]
// LowWitUse: what is known of the access's offsets.
inline constexpr uint64_t kLowWitAligned4 = 1u << 0; // the two offsets' sum is a multiple of 4
inline constexpr uint64_t kLowWitSoConst = 1u << 1;  // the second offset is known: imm[63:32]
// LowSlotLoad / LowSlotStore.
inline constexpr uint64_t kLowSlotRw = 1u << 0;      // the binding is read-write: a load tests the element count
inline constexpr uint64_t kLowSlotRecords = 1u << 1; // a buffer access's operands (a store's always are)
inline constexpr uint64_t kLowSlotSoZero = 1u << 2;  // the second offset is 0: the index may be a record's
inline constexpr uint64_t kLowSlotIdxZero = 1u << 3; // ... and the record index is 0

// LowDescDecode.
inline constexpr uint64_t kLowDecodeAlign = 1u << 0;      // element 3 is made
inline constexpr uint64_t kLowDecodeAlignKnown = 1u << 1; // ... and the host says the base is a multiple of 4
inline constexpr uint64_t kLowDecodeStride = 1u << 2;     // the stride is known: imm[47:32], 0 counted as 1

// LowLdsLoad / LowLdsStore with sub 8: imm bit 0 says the address is proven a multiple of 8 (one 8-byte access is
// then a valid spelling of the two dwords).
inline constexpr uint64_t kLowLdsAlign8 = 1;

// Per-instruction flags (32-bit; bits 0..15 set by lifter, bits 16..31 populated by passes)
enum InstFlag : uint32_t {
    IF_None = 0,
    IF_Dead = 1u << 0,        // removed by DCE / folding
    IF_Clamp = 1u << 1,       // integer saturate (or F16 clamp mirrored in imm)
    IF_NonUniform = 1u << 2,  // descriptor/sampler index requires NonUniformEXT
    IF_LdsInBounds = 1u << 3, // proven max_addr + byte_width <= lds_bytes
    IF_StorageSlot = 1u
        << 4,               // ImgLoad proven by pass_fold (P1) to target a storage UAV slot written by the same shader
    IF_Glc = 1u << 5,       // memory glc (globally coherent / atomic returns old value)
    IF_Dlc = 1u << 6,       // memory dlc
    IF_D16 = 1u << 7,       // 16-bit packed data
    IF_A16 = 1u << 8,       // 16-bit packed image coords
    IF_R128 = 1u << 9,      // 4-dword image resource descriptor
    IF_Unorm = 1u << 10,    // unnormalized image coords
    IF_HasSAddr = 1u << 11, // GlobalLoad/Store/Atomic uses SGPR base address
    IF_IdxEn = 1u << 12,    // buffer idxen
    IF_OffEn = 1u << 13,    // buffer offen
    IF_Signed = 1u << 14,   // signed integer variant
    IF_Short16 = 1u << 15,  // 16-bit buffer/global load/store (ushort/short)
    IF_NonNaNFinite = 1u << 16, // pass-proven non-NaN finite f32 (enables CvtF16F32NoNaN / fast paths)
    IF_FmulFnz = 1u << 17,      // pass-proven finite non-zero operand for FMulLegacy / FMadLegacy
    IF_RangeDirect = 1u << 18,  // pass-proven final host address (no range-table lookup needed)
    IF_TableHiIdent = 1u << 19, // builder AV_TABLEHI & 0xff identity fold
    IF_LdsSyncSubgroup = 1u
        << 20, // L-3: pass_lds requires OpControlBarrier(Subgroup, Workgroup, 0x108) before this LDS op
    IF_LdsSyncWorkgroup = 1u
        << 21, // L-3: pass_lds requires OpControlBarrier(Workgroup, Workgroup, 0x108) before this LDS op
    IF_QuadOutsideZero = 1u << 22, // pass_quad: mask operand bits 4..wave-1 are statically 0
    IF_QuadOutsideOne = 1u << 23,  // pass_quad: mask operand bits 4..wave-1 are statically 1
    IF_QuadWwmIdentity = 1u << 24, // pass_quad: WWM cross-lane read past quad returns quad_outside_identity[id]
    IF_HalfLocal = 1u << 25,       // pass_lockstep: Case-1 MaskAny safe as intra-32-lane OpGroupNonUniformAny in
                                   // convergent/lockstep (no MaskFromLane/sync/barrier in arm)
    IF_PerLane = 1u << 26, // pass_lockstep: Case-1 MaskAny safe per-lane in Independent mode (superset of IF_HalfLocal;
                           // MaskFromLane in arm allowed because per-lane in Independent; K-10)
    IF_QuadUniformDesc = 1u << 27, // pass_quad: pixel ImgSample's image & sampler descriptors are proven quad-uniform
    IF_OutlineHalfLocal = 1u
        << 28, // pass_outline: op proven half_local before SESE outlining (preserved across OutlinedFn)
    IF_ExecBranchLifted = 1u
        << 29, // pass_exec_branch: SESE MaskAny CondBranch lifted to per-lane B1 (verified barrier/xchg/escape-free)
    IF_NonCodeAddr = 1u << 30, // pass_origins: GlobalLoad/SLoad address provably cannot target kPcBase code table
};

// Per-instruction float / conversion proof bits (populated by pass_fold_fnz).
// Each bit has one fixed semantic meaning across all opcodes (never overloaded per op).
enum FpProof : uint32_t {
    FP_None = 0,
    // Forward dataflow proofs (bits 0..11):
    FP_NoNan = 1u << 0,       // operands/result proven non-NaN (CvtF32F16, CvtI32F32, FMed3)
    FP_Finite = 1u << 1,      // operands/result proven finite non-NaN (FAdd/FSub/FMul, FFract, FLog2)
    FP_NoSubnorm = 1u << 2,   // relevant input(s) free of subnormals (FAdd/FSub/FMul, FFloor/FCeil, FFract, FMin/FMax,
                              // FClamp*, FSin/FCos, FCmp)
    FP_NoNegZero = 1u << 3,   // input proven not -0.0 (with FP_NoSubnorm: FClamp*, FSin/FCos)
    FP_NoZeroTie = 1u << 4,   // min/max/med3 cannot suffer a -0/+0 tie or subnormal mismatch (direct GLSL NMin/NMax)
    FP_NonNeg = 1u << 5,      // input proven non-negative non-NaN (FLog2: drop neg_or_nan guard)
    FP_PosNorm = 1u << 6,     // input proven >= 2^-126 non-NaN (FLog2: drop neg_or_nan and is_zero guards)
    FP_NonNegClean = 1u << 7, // input proven non-NaN, >= +0.0, no -0.0, no subnormal (FClamp01/FClampOrd: 1-op NMin)
    FP_CvtLoOk = 1u << 8,     // float->int input proven non-NaN and >= target lower bound (and no -0.0 for U32)
    FP_CvtHiOk = 1u << 9,     // float->int input proven non-NaN and <= target upper bound
    FP_DirectOmod = 1u << 10, // FOutMod input proven safe for direct OpFMul (non-NaN, no +-0/underflow mismatch)
    FP_ByteInput = 1u << 11,  // CvtUByteF32(sub==0) integer input proven in [0, 255] (skip & 0xff)
    // Backward demanded-FP & per-operand proofs (bits 12..19):
    FP_NoZeroSignObs = 1u << 12,   // no consumer observes +0.0 vs -0.0 on this value
    FP_FtzConsumed = 1u << 13,     // on an FTZ device, every consumer flushes or ignores f32 subnormals on this value
    FP_NoNanPayloadObs = 1u << 14, // no consumer observes exact NaN payload bits (Rule 1: any NaN suffices)
    FP_Arg0NoNaN = 1u << 15,       // operand 0 proven not NaN (e.g. FMed3 per-operand IsNan elision)
    FP_Arg1NoNaN = 1u << 16,       // operand 1 proven not NaN
    FP_Arg2NoNaN = 1u << 17,       // operand 2 proven not NaN
    FP_NoPosInf = 1u << 18,        // input proven not +Inf (e.g. FLog2 pow2 check skips a < 0x7f800000)
    FP_FmadNoEdge = 1u << 19,      // FMad product proven finite & non-zero (no 0/Inf edge under const-mul contraction)
    FP_LegacyCheckArg0 = 1u << 20, // zero-check operand 0 only, with FMA(a, b, +0) for the product
    FP_LegacyCheckArg1 = 1u << 21, // zero-check operand 1 only, with FMA(a, b, +0) for the product
};

// Branch hints stored in CondBranch::sub
enum BranchHint : uint8_t {
    BH_Scalar = 0, // s_cbranch_scc0 / scc1
    BH_ExecZ = 1,  // s_cbranch_execz
    BH_ExecNZ = 2, // s_cbranch_execnz
    BH_VccZ = 3,   // s_cbranch_vccz
    BH_VccNZ = 4,  // s_cbranch_vccnz
};

// Execution scope stored in Op::Barrier::sub (passes such as pass_lds may insert Op::Barrier in any block body,
// e.g. right after an LDS write or at a GU join).
// Verifier requirements for Op::Barrier: ty == Ty::Void, args[0..3] == 0, extra.empty(), sub <= Barrier_Subgroup,
// and ins.block == b inside blocks[b].body.
// Writer / pass_lockstep rules:
//   - Barrier_Workgroup (0): emits OpControlBarrier(Workgroup, Workgroup, AcquireRelease | WorkgroupMemory);
//     requires blocks[b].group_uniform or a covering LockstepRegion in WorkgroupLockstep.
//   - Barrier_Subgroup  (1): emits OpControlBarrier(Subgroup, Workgroup, AcquireRelease | WorkgroupMemory);
//     requires convergent mode (wave_mode != Independent, where control flow is subgroup-uniform by section 3B),
//     NOT blocks[b].group_uniform.
enum BarrierScope : uint8_t {
    Barrier_Workgroup = 0,
    Barrier_Subgroup = 1,
};

// Packed MIMG metadata in IrInst::imm for ImgSample / ImgLoad / ImgStore / ImgGetResinfo / ImgAtomic / BvhIntersect
inline constexpr uint64_t pack_img_meta(uint32_t dim, uint32_t dmask, uint32_t naddr, uint32_t nrsrc, uint32_t ndata) {
    return (uint64_t(dim & 7u)) | (uint64_t(dmask & 0xfu) << 8) | (uint64_t(naddr & 0xffu) << 16) |
           (uint64_t(nrsrc & 0xfu) << 24) | (uint64_t(ndata & 0xfu) << 28);
}
inline constexpr uint32_t img_meta_dim(uint64_t imm) {
    return uint32_t(imm & 7u);
}
inline constexpr uint32_t img_meta_dmask(uint64_t imm) {
    return uint32_t((imm >> 8) & 0xfu);
}
inline constexpr uint32_t img_meta_naddr(uint64_t imm) {
    return uint32_t((imm >> 16) & 0xffu);
}
inline constexpr uint32_t img_meta_nrsrc(uint64_t imm) {
    return uint32_t((imm >> 24) & 0xfu);
}
inline constexpr uint32_t img_meta_ndata(uint64_t imm) {
    return uint32_t((imm >> 28) & 0xfu);
}

// Exact unpackers for every other IrInst::imm / IrInst::sub encoding (single source of truth for writers & passes):
// Entry: imm = EntryKind (7:0) | idx (23:8) | arg_kind (31:24)
inline constexpr EntryKind entry_kind(uint64_t imm) {
    return EntryKind(imm & 0xffu);
}
inline constexpr uint32_t entry_index(uint64_t imm) {
    return uint32_t((imm >> 8) & 0xffffu);
}
inline constexpr uint32_t entry_arg_kind(uint64_t imm) {
    return uint32_t((imm >> 24) & 0xffu);
}

// CondBranch: imm = taken_block (31:0) | fallthrough_block (63:32)
inline constexpr BlockId cbranch_taken(uint64_t imm) {
    return BlockId(imm & 0xffffffffu);
}
inline constexpr BlockId cbranch_fall(uint64_t imm) {
    return BlockId(imm >> 32);
}

// Dpp16: imm = dpp_ctrl (8:0) | bound_ctrl (9) | fi (10) | row_mask (14:11) | bank_mask (18:15)
inline constexpr uint64_t pack_dpp16_meta(uint32_t ctrl, bool bc, bool fi, uint32_t rm, uint32_t bm) {
    return uint64_t(ctrl & 0x1ffu) | (uint64_t(bc) << 9) | (uint64_t(fi) << 10) | (uint64_t(rm & 0xfu) << 11) |
           (uint64_t(bm & 0xfu) << 15);
}
inline constexpr uint32_t dpp16_ctrl(uint64_t imm) {
    return uint32_t(imm & 0x1ffu);
}
inline constexpr bool dpp16_bound_ctrl(uint64_t imm) {
    return (imm >> 9 & 1u) != 0;
}
inline constexpr bool dpp16_fi(uint64_t imm) {
    return (imm >> 10 & 1u) != 0;
}
inline constexpr uint32_t dpp16_row_mask(uint64_t imm) {
    return uint32_t((imm >> 11) & 0xfu);
}
inline constexpr uint32_t dpp16_bank_mask(uint64_t imm) {
    return uint32_t((imm >> 15) & 0xfu);
}

// Dpp8: imm = 8 x 3-bit lane selectors (23:0) | fi (24)
inline constexpr uint32_t dpp8_sel(uint64_t imm, int lane) {
    return uint32_t((imm >> (3 * lane)) & 7u);
}
inline constexpr bool dpp8_fi(uint64_t imm) {
    return (imm >> 24 & 1u) != 0;
}

// F16 & 16-bit scalar ops (F16Add..F16Cos, F16Cmp, PackF16, CvtF32F16, CvtF16F32*, IAddU16, ILShr16, ICmp16):
// imm = opsel (7:0) | neg (15:8) | abs (23:16) | clamp (24) | keep_hi (25) | sdwa_dst_sel (28:26) | sdwa_dst_unused
// (30:29) | is_sdwa (31) Normalized across VOP1/VOP2/VOPC/VOP3/SDWA/DPP (0 where the encoding has no field; check
// f16_is_sdwa(imm) to distinguish SDWA BYTE_0 from non-SDWA).
inline constexpr uint64_t pack_f16_meta(uint32_t opsel, uint32_t neg, uint32_t ab, bool clamp, bool keep_hi,
                                        uint32_t sdwa_dsel = 0, uint32_t sdwa_dunused = 0, bool is_sdwa = false) {
    return uint64_t(opsel & 0xffu) | (uint64_t(neg & 0xffu) << 8) | (uint64_t(ab & 0xffu) << 16) |
           (uint64_t(clamp) << 24) | (uint64_t(keep_hi) << 25) | (uint64_t(sdwa_dsel & 7u) << 26) |
           (uint64_t(sdwa_dunused & 3u) << 29) | (uint64_t(is_sdwa) << 31);
}
inline constexpr uint32_t f16_opsel(uint64_t imm) {
    return uint32_t(imm & 0xffu);
}
inline constexpr uint32_t f16_neg(uint64_t imm) {
    return uint32_t((imm >> 8) & 0xffu);
}
inline constexpr uint32_t f16_abs(uint64_t imm) {
    return uint32_t((imm >> 16) & 0xffu);
}
inline constexpr bool f16_clamp(uint64_t imm) {
    return (imm >> 24 & 1u) != 0;
}
inline constexpr bool f16_keep_hi(uint64_t imm) {
    return (imm >> 25 & 1u) != 0;
}
inline constexpr uint32_t f16_sdwa_dst_sel(uint64_t imm) {
    return uint32_t((imm >> 26) & 7u);
}
inline constexpr uint32_t f16_sdwa_dst_unused(uint64_t imm) {
    return uint32_t((imm >> 29) & 3u);
}
inline constexpr bool f16_is_sdwa(uint64_t imm) {
    return (imm >> 31 & 1u) != 0;
}
inline constexpr uint32_t u16_opsel(uint64_t imm) {
    return f16_opsel(imm);
}
inline constexpr bool u16_clamp(uint64_t imm) {
    return f16_clamp(imm);
}
inline constexpr bool u16_keep_hi(uint64_t imm) {
    return f16_keep_hi(imm);
}

// Packed/mixed F16 (FFmaMix*, PkF16*, PkLShl16, PkLShr16):
// imm = opsel (7:0) | opsel_hi (15:8) | neg (23:16) | abs_or_neg_hi (31:24) | clamp (32)
// Note: for FFmaMix*, opsel_hi[k]==1 selects f16 (0=f32) and abs_or_neg_hi holds abs[2:0] (from VOP3P neg_hi).
//       for PkF16*, abs_or_neg_hi holds neg_hi[2:0].
inline constexpr uint64_t pack_pkf16_meta(uint32_t opsel, uint32_t opsel_hi, uint32_t neg, uint32_t abs_or_neg_hi,
                                          bool clamp) {
    return uint64_t(opsel & 0xffu) | (uint64_t(opsel_hi & 0xffu) << 8) | (uint64_t(neg & 0xffu) << 16) |
           (uint64_t(abs_or_neg_hi & 0xffu) << 24) | (uint64_t(clamp) << 32);
}
inline constexpr uint32_t pkf16_opsel(uint64_t imm) {
    return uint32_t(imm & 0xffu);
}
inline constexpr uint32_t pkf16_opsel_hi(uint64_t imm) {
    return uint32_t((imm >> 8) & 0xffu);
}
inline constexpr uint32_t pkf16_neg(uint64_t imm) {
    return uint32_t((imm >> 16) & 0xffu);
}
inline constexpr uint32_t pkf16_abs_or_neg_hi(uint64_t imm) {
    return uint32_t((imm >> 24) & 0xffu);
}
inline constexpr bool pkf16_clamp(uint64_t imm) {
    return (imm >> 32 & 1u) != 0;
}

// MovRelRead / MovRelWrite: imm = base_vgpr (15:0) | vgpr_alloc (31:16)
inline constexpr uint32_t movrel_base(uint64_t imm) {
    return uint32_t(imm & 0xffffu);
}
inline constexpr uint32_t movrel_alloc(uint64_t imm) {
    return uint32_t((imm >> 16) & 0xffffu);
}

// BufLoad / BufStore / BufLoadFmt / BufStoreFmt / BufAtomic:
// Flags live in IrInst::flags (IF_IdxEn, IF_OffEn, IF_Glc, IF_Dlc, IF_D16, IF_Short16).
// imm = inst_offset (31:0) | tbuf_format (39:32) | is_tbuf (40: 1 for MTBUF tbuffer_*, 0 for MUBUF buffer_*)
inline constexpr uint32_t buf_offset(uint64_t imm) {
    return uint32_t(imm & 0xffffffffu);
}
inline constexpr uint32_t buf_tbuf_format(uint64_t imm) {
    return uint32_t((imm >> 32) & 0xffu);
}
inline constexpr bool buf_is_tbuf(uint64_t imm) {
    return (imm >> 40 & 1u) != 0;
}

// Virtual base address for Op::GetPc64 (matches src/emit_state.h kPcBase; code-table loads target [kPcBase, kPcBase +
// 4*code_end_words)).
inline constexpr uint64_t kPcBase = 0x7f0000000000ull;

// LdsRead / LdsWrite / LdsAtomic:
// imm = byte_offset (31:0) | d16_hi_or_rtn (32) | atomic_byte_width (47:40)
inline constexpr uint32_t lds_offset(uint64_t imm) {
    return uint32_t(imm & 0xffffffffu);
}
inline constexpr bool lds_d16_hi(uint64_t imm) {
    return (imm >> 32 & 1u) != 0;
}
inline constexpr bool lds_atomic_rtn(uint64_t imm) {
    return (imm >> 32 & 1u) != 0;
}

// Interp*: imm = attr (7:0) | chan (15:8) | high_or_param (23:16) | clamp (24)
inline constexpr uint32_t interp_attr(uint64_t imm) {
    return uint32_t(imm & 0xffu);
}
inline constexpr uint32_t interp_chan(uint64_t imm) {
    return uint32_t((imm >> 8) & 0xffu);
}
inline constexpr uint32_t interp_param(uint64_t imm) {
    return uint32_t((imm >> 16) & 0xffu);
}
inline constexpr bool interp_high(uint64_t imm) {
    return ((imm >> 16) & 1u) != 0;
}
inline constexpr bool interp_clamp(uint64_t imm) {
    return (imm >> 24 & 1u) != 0;
}

// Export: imm = tgt (7:0) | en (11:8) | compr (12) | done (13) | vm (14)
inline constexpr uint32_t exp_tgt(uint64_t imm) {
    return uint32_t(imm & 0xffu);
}
inline constexpr uint32_t exp_en(uint64_t imm) {
    return uint32_t((imm >> 8) & 0xfu);
}
inline constexpr bool exp_compr(uint64_t imm) {
    return (imm >> 12 & 1u) != 0;
}
inline constexpr bool exp_done(uint64_t imm) {
    return (imm >> 13 & 1u) != 0;
}
inline constexpr bool exp_vm(uint64_t imm) {
    return (imm >> 14 & 1u) != 0;
}

struct IrInst {
    Op op = Op::Invalid;
    Ty ty = Ty::Void;
    uint8_t sub =
        0; // op-specific subcode (CmpPred, AtomicOp, ImgSampleKind, omod 1..3, count, byte_width, extract idx)
    uint8_t fp_mode = 0;        // RDNA2 MODE[3:2] f16/f64 rounding active at this instruction (0=RNE, 3=RTZ)
    uint8_t nresults = 1;       // number of elements if ty == Ty::Tuple
    uint32_t flags = 0;         // InstFlag bits (32-bit; bits 0..15 lifter, bits 16..31 passes)
    BlockId block = 0;          // owning block
    uint32_t orig_pc = 0;       // byte offset in console code (for diagnostics, loop guard, fault records)
    uint64_t imm = 0;           // op-specific immediate / packed metadata
    ValueId args[4] = {};       // fixed operands (0 = unused)
    std::vector<ValueId> extra; // variable operands (Phi [val, pred] pairs, memory/image args, MovRel register list)
    // Analysis annotations (populated by passes, ignored by lifter):
    Scope scope = Scope::Thread;
    uint32_t fp_proof = 0;         // FpProof bits populated by pass_fold_fnz
    uint32_t umin = 0, umax = ~0u; // unsigned integer interval bound
};

struct IrBlock {
    BlockId id = 0;
    std::vector<ValueId> phis;
    std::vector<ValueId> body;
    ValueId term = 0;
    std::vector<BlockId> preds;
    std::vector<BlockId> succs;
    int32_t region_id = -1;     // innermost LockstepRegion index in IrModule::regions (-1 = Normal)
    bool group_uniform = false; // populated by uniformity pass (Scope >= Workgroup)
    bool dewaterfalled = false; // populated by waterfall pass
    bool dead = false;
    uint32_t rpo_pos = ~0u; // its place in IrModule::rpo as set_rpo() left it; read through IrModule::rpo_pos()
};

// Nested lockstep region tree for wave64-on-32 cross-half ops in non-GU CF (S1: supports Kind 2 inside Kind 1).
struct LockstepRegion {
    RegionKind kind = RegionKind::Normal;
    int32_t parent = -1; // enclosing LockstepRegion index, or -1 if top-level
    BlockId entry = 0;
    BlockId exit = 0;
    std::vector<BlockId> blocks;
    ValueId live_var = 0; // per-wave B1 liveness predicate (distinct from architectural exec)
};

// Repeated single-entry single-exit region outlined into a DontInline helper function (pass_outline / spv_outline).
// Its instructions stay in IrModule::insts; its blocks are marked dead in the main graph (`blocks[0]` is entry).
struct OutlinedFn {
    std::vector<BlockId> blocks;
    std::vector<ValueId> params;
    std::vector<ValueId> ret_vals;
    std::vector<Ty> ret_tys;
    bool has_cross_lane = false;
    Cfg cfg;
    Structure st;

    // Production outlines keep their IR block IDs in the CFG. Standalone
    // outlines can instead supply only a local CFG and global structure events.
    bool has_ir_block_order() const {
        return !blocks.empty() && cfg.order.size() == blocks.size() && cfg.order.front() == blocks.front();
    }
};

// Per-site descriptor / address origin facts populated by pass_fold / descriptor-origin pass (S6).
struct MemOrigin {
    uint8_t kind = 0;       // 0=unknown, 1=root_arg, 2=ubo_table, 3=code_table, 4=literal_sampler, 5=direct_host
    uint8_t arg_cls = 0;    // ArgKind when kind == 1
    uint16_t arg_idx = 0;   // root_param / table index / sampler spec_id
    uint32_t const_off = 0; // constant byte offset when known
};

// Settled layers interface: static descriptor slot needing an R64_UINT storage view for 64-bit image atomics.
using xlat::Atomic64Slot;

// Live-out architectural register snapshot at each Op::Return block when compute_shell == true.
// Serves both as compute-shell writeback values in the emitter and as liveness roots for DCE passes.
struct ShellReturnState {
    BlockId block = 0;
    ValueId exec = 0;                               // Ty::Mask (always present)
    ValueId scc = 0;                                // Ty::B1 (0 if program never writes SCC)
    std::vector<std::pair<uint16_t, ValueId>> regs; // (arch reg 0..125 or 256..511, final Ty::U32 ValueId)
};

struct IrModule {
    // Program metadata (from Container / FSSM / PSV0 / Input)
    Stage stage = Stage::compute;
    int wave = 64;
    bool compute_shell = false; // test compute shell (stage_compute_test)
    bool builder = false;       // XboxBvhBuilder root-table compute launch
    bool pops = false;          // fragment pixel interlock (LOAD_COLLISION_WAVEID)
    uint32_t rsrc2 = 0;
    uint32_t group[3] = {1, 1, 1};
    uint32_t lds_bytes = 0;
    uint32_t vgprs = 0;
    uint32_t arg_base = 0;
    uint32_t gs_max_vertices = 0;
    uint32_t mesh_max_vertices = 0;
    uint32_t mesh_max_primitives = 0;
    uint8_t init_fp_mode = 0;  // initial MODE[3:2] (f16/f64 rounding: 0=RNE, 3=RTZ)
    uint8_t init_mode_raw = 0; // initial MODE[7:0] (includes denormal bits [7:4])
    RootSig rs;
    std::vector<SigElement> isg, osg;
    // the FSSM's parameter slots (parts.h): a vertex or mesh program's exports, a pixel program's inputs; empty when
    // the payload lists none or the program came without one (then the shells number registers in order)
    std::vector<ParamSlot> slots;

    // Code words pointer (for s_getpc constant table reads; non-owning, valid for translate() lifetime)
    const uint32_t* code = nullptr;
    uint32_t code_words = 0;
    uint32_t code_end_words = 0;

    // SSA storage
    std::vector<IrInst> insts;   // 1-based; insts[0] is dummy Invalid
    std::vector<IrBlock> blocks; // 0-based; blocks[0] is entry
    std::vector<BlockId> rpo;    // blocks in reverse post-order
    // The order, and each block's place in it. A module whose `rpo` was written directly still answers rpo_pos()
    // rightly: a block's recorded place is used only where the order still has the block there.
    void set_rpo(const std::vector<BlockId>& order) {
        rpo = order;
        for (uint32_t k = 0; k < rpo.size(); k++)
            if (rpo[k] < blocks.size())
                blocks[rpo[k]].rpo_pos = k;
    }
    // A block's place in `rpo`; ~0u for a block the order does not hold.
    uint32_t rpo_pos(BlockId b) const {
        if (b < blocks.size())
            if (const uint32_t p = blocks[b].rpo_pos; p < rpo.size() && rpo[p] == b)
                return p;
        for (uint32_t k = 0; k < rpo.size(); k++)
            if (rpo[k] == b)
                return k;
        return ~0u;
    }
    std::vector<ValueId> entry_values; // hoisted constants/entries/undefs at entry

    // Well-known entry values (populated by lifter)
    ValueId v_res_base = 0, v_smp_base = 0, v_safe_addr = 0;
    ValueId v_exec_init = 0;
    ValueId v_tid[3] = {}, v_gid[3] = {};
    std::vector<ValueId> v_root_args;

    // Whole-program analysis outputs (populated by passes)
    WaveMode wave_mode = WaveMode::Independent; // legacy/emitter slot; stage rules (choose_wave_mode_*) own the mode
                                                // decision, never passes
    uint32_t passes_run = 0;   // bitmask of PassBit; checked by native shells/writers before accepting unchecked ops
    uint32_t low_families = 0; // bitmask of LowFamily: the families lower.h has lowered (their High ops are gone)
    bool low_module_ro_mem = false;
    // lower_buf.cpp's descriptor plan for the module (desc_plan.h), made before any access changed op: the memory
    // writer applies it instead of planning from instructions that are no longer what its planners read.
    std::shared_ptr<const mem::DescPlan> low_desc_plan;
    // Resolved sampler plans for Op::LowImgSampler (lower_img.cpp -> spv_serialize_img.cpp).
    struct LowSamplerPlan {
        struct Words {
            uint32_t w[4] = {};
        };
        std::vector<Words> literals;
        bool loaded = false;
    };
    std::vector<LowSamplerPlan> low_samplers;
    // The module this one was lowered from, as the passes left it (lower_to_low sets it before it changes
    // anything; null in a module no family is lowered in). What an instruction *is* (the load a descriptor word
    // came from, the block and offset it names) is read through as_lifted(), which is the same before, during
    // and after lowering: an op a family rewrote keeps its ValueId, and an instruction lowering made is its own.
    std::shared_ptr<const IrModule> low_from;
    const IrInst& as_lifted(ValueId v) const;
    Refusal pass_refusal; // non-none if a pass proves the program cannot be translated; stage rules return it (passes
                          // never refuse directly)
    bool lds_wave_independent = false; // L-3: set true ONLY by pass_lds when zero intra-wave/cross-half hazards exist
    bool lds_zero_computed = false;    // set true ONLY by pass_lds when lds_zero_ranges is populated
    std::vector<std::pair<uint32_t, uint32_t>>
        lds_zero_ranges;         // [start_word, end_word) LDS ranges that may be read before every lane writes them
    bool quad_sound = false;     // set true ONLY by pass_quad when Stage::pixel passes the quad screen
    bool cbv_words_done = false; // pass_cbv_words ran (it runs once)
    // Phase 2.2: per-value known-bits facts injected by pass_const_spec for partial-mask UserData/CBV facts
    // (empty when no partial-mask constant specialization facts were supplied).
    std::unordered_map<ValueId, KnownBits32> specialized_known_bits;
    bool lockstep_has_non_gu_barrier = false; // pass_lockstep fact: live workgroup barrier / IF_LdsSyncWorkgroup (or
                                              // Barrier_Subgroup at w64 && sg<64) in non-GU block
    std::vector<BlockId> lockstep_non_gu_xchg_blocks; // pass_lockstep fact: non-GU blocks holding cross-half
                                                      // ops/MaskFromLane/barriers that would need a LockstepRegion
    std::string
        lockstep_region_reason; // pass_lockstep fact: summary of why lockstep regions would be needed (empty if none)
    std::unordered_map<ValueId, uint32_t>
        quad_outside_identity; // IF_QuadWwmIdentity op -> 32-bit identity for lanes >= 4
    // pass_regions fact (Input::enable_wave_groups, pass_regions.h wave_groups_of): host workgroups per console group,
    // > 1 when each console wave runs as its own host workgroup. Then the host workgroup is one console wave
    // (is_single_wave_compute), so every wave-uniform branch is group-uniform and needs no lockstep region.
    uint32_t wave_groups = 1;
    bool uses_psb = false;
    bool uses_lds = false;
    bool uses_images = false;
    bool uses_samplers = false;
    bool uses_quad = false;
    bool uses_quad_lod = false;
    bool uses_getpc = false;
    bool uses_lane_id = false;
    bool uses_fetch = false;
    bool uses_image_int64_atomics = false;
    uint32_t block_bytes[4] = {};
    std::vector<Atomic64Slot> atomic64_slots;
    std::vector<LockstepRegion> regions; // nested wave64-on-32 lockstep region tree (S1)
    std::vector<OutlinedFn> outlined;    // outlined helper functions (pass_outline / spv_outline)
    bool pre_outline_valid = false;      // choose_wave_mode_compute snapshot captured before pass_outline
    WaveMode pre_outline_mode = WaveMode::Independent;
    uint32_t pre_outline_sg = 0;
    uint32_t pre_outline_eo = 0;
    uint32_t pre_outline_req_passes = 0;
    std::unordered_map<ValueId, MemOrigin> mem_origins; // per-site descriptor/range facts (S6)
    // Front-end metadata / provenance / descriptor planning state:
    bool all_addresses_from_descriptors = false; // set by pass_origins when zero unknown-origin addresses remain
    struct StaticMeta {
        bool has_no_uav = false;              // PRIV+FSSM-proven zero UAVs in shader
        std::vector<FssmDescLoad> desc_loads; // sorted by code byte offset pc
    } static_meta;
    std::vector<ShellReturnState> shell_returns; // populated ONLY when compute_shell == true
    std::array<uint8_t, 512> shell_written{};    // 1 if compute_shell program writes arch reg 0..511
    bool shell_wrote_scc = false;                // true if compute_shell program writes SCC

    // Constant interning
    std::unordered_map<uint64_t, ValueId> c32_map; // key = (uint64_t(ty) << 32) | bits
    std::unordered_map<uint64_t, ValueId> c64_map;
    ValueId c_true = 0, c_false = 0, c_mask_zero = 0, c_mask_all = 0;
    // Surviving guest TLAS+0x30 root-load ValueIds that pass_rayquery could not eliminate.
    std::vector<ValueId> sw_tlas_header_loads;

    IrModule() { insts.emplace_back(); }

    ValueId add(BlockId blk, IrInst ins) {
        ins.block = blk;
        const ValueId id = ValueId(insts.size());
        insts.push_back(std::move(ins));
        if (insts[id].op == Op::Phi)
            blocks[blk].phis.push_back(id);
        else if (insts[id].op == Op::Branch || insts[id].op == Op::CondBranch || insts[id].op == Op::Return)
            blocks[blk].term = id;
        else
            blocks[blk].body.push_back(id);
        return id;
    }

    ValueId add_entry(IrInst ins) {
        ins.block = 0;
        const ValueId id = ValueId(insts.size());
        insts.push_back(std::move(ins));
        entry_values.push_back(id);
        return id;
    }

    ValueId c32(uint32_t bits, Ty ty = Ty::U32) {
        const uint64_t key = (uint64_t(ty) << 32) | bits;
        if (auto it = c32_map.find(key); it != c32_map.end())
            return it->second;
        IrInst ins;
        ins.op = Op::Const32;
        ins.ty = ty;
        ins.imm = bits;
        ins.scope = Scope::Global;
        if (ty == Ty::U32)
            ins.umin = ins.umax = bits;
        const ValueId id = add_entry(ins);
        c32_map[key] = id;
        return id;
    }

    ValueId c64(uint64_t bits, Ty ty = Ty::U64) {
        if (ty == Ty::U64) {
            if (auto it = c64_map.find(bits); it != c64_map.end())
                return it->second;
        }
        IrInst ins;
        ins.op = Op::Const64;
        ins.ty = ty;
        ins.imm = bits;
        ins.scope = Scope::Global;
        const ValueId id = add_entry(ins);
        if (ty == Ty::U64)
            c64_map[bits] = id;
        return id;
    }

    ValueId cbool(bool v) {
        ValueId& slot = v ? c_true : c_false;
        if (slot)
            return slot;
        IrInst ins;
        ins.op = Op::ConstBool;
        ins.ty = Ty::B1;
        ins.imm = v ? 1u : 0u;
        ins.scope = Scope::Global;
        slot = add_entry(ins);
        return slot;
    }

    ValueId cmask(bool all_ones) {
        ValueId& slot = all_ones ? c_mask_all : c_mask_zero;
        if (slot)
            return slot;
        IrInst ins;
        ins.op = Op::MaskConst;
        ins.ty = Ty::Mask;
        ins.imm = all_ones ? ~0ull : 0ull;
        ins.scope = Scope::Global;
        slot = add_entry(ins);
        return slot;
    }

    bool is_const32(ValueId id, uint32_t& out) const {
        if (!id || id >= insts.size() || insts[id].op != Op::Const32)
            return false;
        out = uint32_t(insts[id].imm);
        return true;
    }

    bool is_const_bool(ValueId id, bool& out) const {
        if (!id || id >= insts.size() || insts[id].op != Op::ConstBool)
            return false;
        out = insts[id].imm != 0;
        return true;
    }

    bool is_const_mask(ValueId id, bool& all_ones) const {
        if (!id || id >= insts.size() || insts[id].op != Op::MaskConst)
            return false;
        if (insts[id].imm == 0) {
            all_ones = false;
            return true;
        }
        if (insts[id].imm == ~0ull) {
            all_ones = true;
            return true;
        }
        return false;
    }
};

inline const IrInst& IrModule::as_lifted(ValueId v) const {
    return low_from && v < low_from->insts.size() ? low_from->insts[v] : insts[v];
}

const char* op_name(Op op);
const char* ty_name(Ty ty);
const char* scope_name(Scope sc);
const char* wave_mode_name(WaveMode wm);

// Single authoritative launch-input scope table (U2-6; defined in pass_uniformity.cpp, callable from lifter & passes).
Scope launch_entry_scope(const IrModule& m, const IrInst& ins);

// Whole-program memory-store/atomic presence check (U2-2c; shared by pass_uniformity and stage wave-mode rules).
bool module_has_memory_store(const IrModule& m, bool include_lds = true);

// Verifies structural, SSA dominance, Phi alignment, LDS width, and type invariants.
bool verify_ir(const IrModule& m, const Cfg& g, std::string& err);

// Human-readable dump for debugging and tests.
std::string print_ir(const IrModule& m);

} // namespace xlat::ir
