// Shared internal wave/quad/xchg/DPP helpers across spv_wave*.cpp compilation units.
#pragma once

#include "half_form.h"
#include "ir_pred.h"
#include "spv_emit.h"

#include <cstdint>
#include <optional>

namespace xlat::ir::wave_detail {

enum : uint32_t {
    G_UMin = 38,
    G_PackHalf2x16 = 58,
    G_UnpackHalf2x16 = 62,
    G_FindILsb = 73,
    G_NMin = 79,
    G_NMax = 80,
    GroupOpReduce = 0,
};
enum : uint16_t {
    OpSGreaterThan = 173,
    OpSGreaterThanEqual = 175,
    OpSLessThan = 177,
    OpSLessThanEqual = 179,
    OpGroupNonUniformIAdd = 349,
    OpGroupNonUniformSMin = 353,
    OpGroupNonUniformUMin = 354,
    OpGroupNonUniformFMin = 355,
    OpGroupNonUniformSMax = 356,
    OpGroupNonUniformUMax = 357,
    OpGroupNonUniformFMax = 358,
    OpGroupNonUniformBitwiseAnd = 359,
    OpGroupNonUniformBitwiseOr = 360,
    OpGroupNonUniformBitwiseXor = 361,
};

// spv_wave_helpers.cpp
uint32_t emit_mbcnt(SpvEmitCtx& ctx, const IrInst& ins, uint32_t mask, uint32_t acc);
bool is_const_all_ones_mask(const IrModule& ir, ValueId v);
bool is_mask_entry_val(const IrModule& ir, ValueId v);
bool is_full_subgroup_stage(const SpvEmitCtx& ctx);
bool is_full_wave_mask_entry(const SpvEmitCtx& ctx, ValueId v);
bool is_lane0_mask_entry(const SpvEmitCtx& ctx, ValueId v);
uint32_t emit_broadcast_first_u32(SpvEmitCtx& ctx, uint32_t src_u32);
void quad_caps(SpvEmitCtx& ctx);
uint32_t quad_corner(SpvEmitCtx& ctx);
uint32_t quad_wwm_outside(SpvEmitCtx& ctx, ValueId id);
uint32_t quad_bcast(SpvEmitCtx& ctx, uint32_t v, uint32_t corner);
uint32_t quad_swap(SpvEmitCtx& ctx, uint32_t v, uint32_t dir);
bool pixel_quad_masks_enabled(const SpvEmitCtx& ctx);
std::optional<bool> wqm_on_quad_vote_edge(const IrModule& ir, const IrInst& wqm);
uint32_t quad_any_b1(SpvEmitCtx& ctx, uint32_t b);
uint32_t by_corner(SpvEmitCtx& ctx, const uint32_t v[4], uint32_t ty);
uint32_t quad_ballot_u32(SpvEmitCtx& ctx, uint32_t b);
uint32_t quad_read_dyn(SpvEmitCtx& ctx, uint32_t v, uint32_t lane_u32);
uint32_t quad_spill_var(SpvEmitCtx& ctx, ValueId vgpr_val, uint32_t lane);
uint32_t exec_half_u32(SpvEmitCtx& ctx, ValueId exec_vid);
uint32_t to_half_shuf_lane(SpvEmitCtx& ctx, uint32_t sl_0_31);
uint32_t lane_active_in_half(SpvEmitCtx& ctx, uint32_t exec_half, uint32_t sl_0_31);
uint32_t emit_read_lane_val(SpvEmitCtx& ctx, uint32_t src_u32, uint32_t lane_u32);
uint32_t wqm32(SpvEmitCtx& ctx, uint32_t x);
void dpp16_quad_sources(uint32_t ctrl, int src[4]);
bool check_xchg_safe(SpvEmitCtx& ctx, const IrInst& ins);

constexpr uint32_t kBatchSlots = 8u;

// spv_wave_xchg.cpp
bool is_wave_uniform_src(const SpvEmitCtx& ctx, ValueId v);
void ensure_wave_scan_meta(SpvEmitCtx& ctx);
bool subgroup_all_lanes_active(SpvEmitCtx& ctx, BlockId blk);
bool exec_equals_active_subgroup(SpvEmitCtx& ctx, BlockId blk, ValueId exec_vid);
bool is_mask_known_nonzero(SpvEmitCtx& ctx, BlockId blk, ValueId M, bool half_only);
void emit_wave64_first_lane_parts(SpvEmitCtx& ctx, BlockId blk, ValueId exec_vid, uint32_t ev, uint32_t& sub_lane_out,
                                  uint32_t& want_hi_out);
uint32_t emit_xchg_read_half_val(SpvEmitCtx& ctx, uint32_t shuf_u32, uint32_t want_hi);
ValueId strip_bc(const IrModule& ir, ValueId v);
bool match_half_swap_pair(SpvEmitCtx& ctx, ValueId r1_id, ValueId& out_r2_id, bool allow_f16_add = false);
uint32_t xchg_batch_bank_wbase(SpvEmitCtx& ctx, uint32_t& out_arr);
bool try_emit_xchg_batch(SpvEmitCtx& ctx, ValueId first_id, const IrInst& first_ins);

// spv_wave_dpp.cpp
bool try_emit_dpp_reduction(SpvEmitCtx& ctx, ValueId first_id, const IrInst& first_ins);

} // namespace xlat::ir::wave_detail
