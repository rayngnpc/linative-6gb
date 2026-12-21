// Shared internal types and helpers across spv_image*.cpp compilation units.
#pragma once

#include "spv_image.h"
#include "spv_mem_impl.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace xlat::ir::image {

// any active lane still needing a proven sampler word. When adding a constraint yields a contradiction (empty set of
// lanes), the branch/fallback is unreachable for every active lane of the sample and needs no sampler proof.
struct Need {
    struct Lit {
        ValueId atom; // canonical B1 or Mask SSA id
        bool sign;    // true => bit is 1, false => bit is 0
    };
    std::vector<Lit> lits;
    // In WaveMode::Independent outside the pixel quad model, every Ty::Mask is a single per-lane bit and MaskAny(m)
    // lowers identically to MaskLaneBit(m), so MaskAny(m) == true implies m == true for the lane (and vice versa).
    // Inside the pixel quad model in WaveMode::Independent (indep_per_lane), IF_PerLane|IF_QuadOutsideZero MaskAny ops
    // also lower per-lane.
    bool indep_mask_any = false;
    bool indep_per_lane = false;
};

struct SamplerFrame {
    ValueId v;
    Need need;
};

// spv_image_need.cpp
bool lane_bit_implies(const IrModule& ir, ValueId a, ValueId e, int depth = 0);
bool const_u32(const IrModule& ir, ValueId v, uint32_t& out);
bool const_bool_or_mask(const IrModule& ir, ValueId v, bool& out);
bool is_retreating_edge(const Cfg& g, BlockId pred, BlockId dst);
bool phi_has_retreating(const Cfg& g, const IrInst& phi);
Need restrict_need_to_header(const IrModule& ir, const Cfg& g, const Need& n, BlockId hdr, bool& dropped);
bool fwd_cbranch_edge(const IrModule& ir, const Cfg& g, BlockId pr, BlockId dst, ValueId& cond, bool& edge_sign);
bool need_implies(const IrModule& ir, const Cfg& g, const Need& n, ValueId v, bool sign);
bool need_add_lit(const IrModule& ir, const Cfg& g, Need& n, ValueId v, bool sign, int depth = 0);
bool is_loaded_sampler_op(const IrModule& ir, const IrInst& d);
bool sampler_word(const IrModule& ir, const Cfg& g, ValueId v, std::vector<uint32_t>& lits, bool& loaded,
                  std::vector<SamplerFrame>& stack, const Need& need, uint32_t& budget);
const Cfg& active_cfg_for(const WordScope& sc, BlockId blk);
bool build_init_need(const WordScope& sc, const Cfg& g, const IrInst& ins, Need& init_need,
                     std::vector<std::pair<ValueId, bool>>& dom_guards);

// spv_image_class.cpp
ValueId strip_word_wrappers(const IrModule& ir, ValueId v);
bool extract_unique_root_dword(const IrModule& ir, const mem::RootWord& rw, uint16_t& out_dword);
bool slot_has_unique_root_dword_origin(const IrModule& ir, uint8_t blk, uint16_t byte_offset, uint16_t expected_dword);

// spv_image_sample.cpp

} // namespace xlat::ir::image
