// TLAS/instance-mask, cull-flag, and triangle-hit region matching for pass_rayquery.
#include "pass_rayquery_internal.h"

#include <algorithm>
#include <cstdio>
#include <unordered_map>
#include <unordered_set>

namespace xlat::ir::rq_detail {

//   pre_val = Lo32(ILShr64(Pack64(d0, IAnd(d1, 0xffff)), 8))
// Returns true and sets d0, d1.
bool match_tlas_base_shr8(const IrModule& m, ValueId v, ValueId entry_exec, ValueId& out_d0, ValueId& out_d1) {
    v = peel_lane_select_new(m, v, entry_exec);
    if (!v || v >= m.insts.size() || m.insts[v].op != Op::Lo32)
        return false;
    const ValueId sh = strip_cast(m, m.insts[v].args[0]);
    if (!sh || sh >= m.insts.size() || m.insts[sh].op != Op::ILShr64)
        return false;
    uint32_t sh_amt = 0;
    if (!get_const_u32(m, m.insts[sh].args[1], sh_amt) || sh_amt != 8)
        return false;
    const ValueId pk = strip_cast(m, m.insts[sh].args[0]);
    if (!pk || pk >= m.insts.size() || m.insts[pk].op != Op::Pack64)
        return false;
    const ValueId d0 = strip_cast(m, m.insts[pk].args[0]);
    ValueId d1 = strip_cast(m, m.insts[pk].args[1]);
    if (d1 && d1 < m.insts.size() && m.insts[d1].op == Op::IAnd) {
        uint32_t m0 = 0, m1 = 0;
        if (get_const_u32(m, m.insts[d1].args[1], m1) && (m1 == 0xffffu || m1 == 0xffu))
            d1 = strip_cast(m, m.insts[d1].args[0]);
        else if (get_const_u32(m, m.insts[d1].args[0], m0) && (m0 == 0xffffu || m0 == 0xffu))
            d1 = strip_cast(m, m.insts[d1].args[1]);
    }
    out_d0 = d0;
    out_d1 = d1;
    return d0 != 0 && d1 != 0;
}

// Trace `v` through Copy/Bitcast/Phi/LaneSelect inside `loop_body` to find an originating GlobalLoad.4.
bool comes_from_global_load4_chan(const IrModule& m, const std::unordered_set<BlockId>& loop_body,
                                  const std::vector<BlockId>& def_blk, ValueId v, uint32_t want_chan,
                                  ValueId& out_gload, int depth = 0) {
    if (!v || v >= m.insts.size() || depth > 10)
        return false;
    v = strip_cast(m, v);
    const IrInst& ins = m.insts[v];
    if (ins.op == Op::Extract && ins.sub == want_chan) {
        const ValueId src = ins.args[0];
        if (src && src < m.insts.size() && (m.insts[src].op == Op::GlobalLoad || m.insts[src].op == Op::SLoad) &&
            m.insts[src].sub == 4 && def_blk[src] != UINT32_MAX && loop_body.count(def_blk[src])) {
            out_gload = src;
            return true;
        }
    }
    if (ins.op == Op::LaneSelect || ins.op == Op::Select) {
        if (comes_from_global_load4_chan(m, loop_body, def_blk, ins.args[1], want_chan, out_gload, depth + 1))
            return true;
        return comes_from_global_load4_chan(m, loop_body, def_blk, ins.args[2], want_chan, out_gload, depth + 1);
    }
    if (ins.op == Op::Phi && def_blk[v] != UINT32_MAX && loop_body.count(def_blk[v])) {
        for (size_t k = 0; k + 1 < ins.extra.size(); k += 2) {
            if (comes_from_global_load4_chan(m, loop_body, def_blk, ins.extra[k], want_chan, out_gload, depth + 1))
                return true;
        }
    }
    return false;
}

// Match DXC's instance mask check on `inst_w0` (Extract 0 of instance GlobalLoad.4):
//   Case A (single-bit constant): ilshr(inst_w0, K) with 24<=K<=31 -> iand(..., select(type!=7, 1, 0)) -> != 0
//   Case B (multi-bit constant/SSA shifted): ilshr(inst_w0, 24) -> iand(..., mask) -> != 0
//   Case C (direct high-byte AND): iand(inst_w0, MASK << 24) or iand(inst_w0, ishl(mask, 24)) -> != 0
//   Case D (unsigned high-bits range compare): icmp.ult((1u << k) - 1, inst_w0) for 24<=k<=31
//          (e.g. 0x00ffffff < inst_w0 => 0xff, 0x3fffffff < inst_w0 => 0xc0, 0x7fffffff < inst_w0 => 0x80)
bool find_instance_mask(const IrModule& m, const std::unordered_set<BlockId>& loop_body,
                        const std::vector<BlockId>& def_blk, ValueId inst_gload, ValueId& out_mask_val,
                        uint32_t& out_const_mask, bool& out_dynamic) {
    for (BlockId b : loop_body) {
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;

            // Cases A & B: ilshr(inst_w0, 24..31) -> iand
            if (ins.op == Op::ILShr) {
                uint32_t sh = 0;
                if (!get_const_u32(m, ins.args[1], sh) || sh < 24 || sh > 31)
                    continue;
                ValueId gl = 0;
                if (!comes_from_global_load4_chan(m, loop_body, def_blk, ins.args[0], 0, gl) || gl != inst_gload)
                    continue;
                for (ValueId uid : m.blocks[b].body) {
                    const IrInst& uins = m.insts[uid];
                    if ((uins.flags & IF_Dead) || uins.op != Op::IAnd)
                        continue;
                    if (uins.args[0] != id && uins.args[1] != id)
                        continue;
                    const ValueId other = (uins.args[0] == id) ? uins.args[1] : uins.args[0];
                    if (sh > 24) {
                        uint32_t c1 = 0;
                        bool is_bit = (get_const_u32(m, other, c1) && c1 == 1);
                        if (!is_bit && other && other < m.insts.size() && m.insts[other].op == Op::Select) {
                            uint32_t t1 = 0, t2 = 0;
                            if (get_const_u32(m, m.insts[other].args[1], t1) &&
                                get_const_u32(m, m.insts[other].args[2], t2) &&
                                ((t1 == 1 && t2 == 0) || (t1 == 0 && t2 == 1)))
                                is_bit = true;
                        }
                        if (is_bit) {
                            out_const_mask = 1u << (sh - 24u);
                            out_mask_val = 0;
                            out_dynamic = false;
                            return true;
                        }
                    } else {
                        uint32_t cm = 0;
                        if (get_const_u32(m, other, cm)) {
                            out_const_mask = cm & 0xffu;
                            out_mask_val = 0;
                            out_dynamic = false;
                            return true;
                        }
                        if (other && other < m.insts.size() && m.insts[other].op == Op::Select) {
                            uint32_t t1 = 0, t2 = 0;
                            if (get_const_u32(m, m.insts[other].args[1], t1) &&
                                get_const_u32(m, m.insts[other].args[2], t2) &&
                                ((t1 == 1 && t2 == 0) || (t1 == 0 && t2 == 1))) {
                                out_const_mask = 1u;
                                out_mask_val = 0;
                                out_dynamic = false;
                                return true;
                            }
                        }
                        if (def_blk[other] != UINT32_MAX && !loop_body.count(def_blk[other])) {
                            out_const_mask = 0;
                            out_mask_val = other;
                            out_dynamic = true;
                            return true;
                        }
                    }
                }
            }

            // Case C: direct IAnd(inst_w0, MASK<<24) or IAnd(inst_w0, ishl(mask, 24))
            if (ins.op == Op::IAnd) {
                for (int side = 0; side < 2; ++side) {
                    ValueId gl = 0;
                    if (!comes_from_global_load4_chan(m, loop_body, def_blk, ins.args[side], 0, gl) || gl != inst_gload)
                        continue;
                    const ValueId other = strip_cast(m, ins.args[1 - side]);
                    uint32_t cm = 0;
                    if (get_const_u32(m, other, cm) && (cm & 0x00ffffffu) == 0u && (cm >> 24) != 0u) {
                        out_const_mask = cm >> 24;
                        out_mask_val = 0;
                        out_dynamic = false;
                        return true;
                    }
                    if (other && other < m.insts.size() && m.insts[other].op == Op::IShl) {
                        uint32_t sh24 = 0;
                        const ValueId mval = strip_cast(m, m.insts[other].args[0]);
                        if (get_const_u32(m, m.insts[other].args[1], sh24) && sh24 == 24u && mval &&
                            def_blk[mval] != UINT32_MAX && !loop_body.count(def_blk[mval])) {
                            out_const_mask = 0;
                            out_mask_val = mval;
                            out_dynamic = true;
                            return true;
                        }
                    }
                }
            }

            // Case D: unsigned range compare C < inst_w0 (icmp.1) or inst_w0 > C (icmp.4)
            // where C == (1u << k) - 1 for 24 <= k <= 31, OR signed `inst_w0 < 0` (`0 > inst_w0`) => bit 31 => 0x80.
            if (ins.op == Op::ICmp && !(ins.sub & 16u)) {
                const uint32_t pred = ins.sub & 7u;
                ValueId c_arg = 0, w_arg = 0;
                if (pred == uint32_t(CmpPred::LT)) {
                    c_arg = ins.args[0];
                    w_arg = ins.args[1];
                } else if (pred == uint32_t(CmpPred::GT)) {
                    w_arg = ins.args[0];
                    c_arg = ins.args[1];
                }
                uint32_t cval = 0;
                ValueId gl = 0;
                if (c_arg && get_const_u32(m, c_arg, cval) &&
                    comes_from_global_load4_chan(m, loop_body, def_blk, w_arg, 0, gl) && gl == inst_gload) {
                    for (uint32_t k = 24; k <= 31; ++k) {
                        const uint32_t want = (1u << k) - 1u;
                        if (cval == want) {
                            out_const_mask = (0xffu << (k - 24u)) & 0xffu;
                            out_mask_val = 0;
                            out_dynamic = false;
                            return true;
                        }
                    }
                }
            }
            if (ins.op == Op::ICmp && (ins.sub & 16u)) {
                const uint32_t pred = ins.sub & 7u;
                ValueId c_arg = 0, w_arg = 0;
                if (pred == uint32_t(CmpPred::LT)) {
                    w_arg = ins.args[0];
                    c_arg = ins.args[1];
                } else if (pred == uint32_t(CmpPred::GT)) {
                    c_arg = ins.args[0];
                    w_arg = ins.args[1];
                }
                uint32_t cval = 1;
                ValueId gl = 0;
                if (c_arg && get_const_u32(m, c_arg, cval) && cval == 0u &&
                    comes_from_global_load4_chan(m, loop_body, def_blk, w_arg, 0, gl) && gl == inst_gload) {
                    out_const_mask = 0x80u;
                    out_mask_val = 0;
                    out_dynamic = false;
                    return true;
                }
            }
        }
    }
    return false;
}

// Match DXC's face-cull factor inside the instance transform block:
//   %a = ibfe_u(inst_w1, 24, 8)
//   %b = ixor(%a, 1)
//   %c = ibfe_s(%b, 0, 2)
//   %d = iand(1, %c)
//   %e = imul24_s(%c, %d)
//   %f = imul24_s(CULL_CONST, %e)  --> CULL_CONST in {0, 1, 0xffffffff (-1)}
bool find_cull_factor(const IrModule& m, const std::unordered_set<BlockId>& loop_body,
                      const std::vector<BlockId>& def_blk, ValueId inst_gload, int32_t& out_cull,
                      ValueId* out_dyn_ray_flags, const Cfg* g_ptr, BlockId pre_blk, BlockId hdr_blk,
                      ValueId entry_exec) {
    for (BlockId b : loop_body) {
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || ins.op != Op::IMul24S)
                continue;
            // Check if one operand is a constant in {0, 1, -1} (or dynamic `max(-1, ibfe_s(ray_flags, 4, 2))`)
            // and the other is IMul24S(c, iand(1, c)) derived from instance flags byte.
            for (int side = 0; side < 2; ++side) {
                uint32_t cc = 0;
                const bool is_const =
                    get_const_u32(m, ins.args[side], cc) && (cc == 0u || cc == 1u || cc == 0xffffffffu);
                ValueId dyn_rf = 0;
                if (!is_const && out_dyn_ray_flags) {
                    const ValueId v = peel_lane_select_new(m, ins.args[side]);
                    if (v && v < m.insts.size() && m.insts[v].op == Op::IMaxS) {
                        ValueId bfe = 0;
                        for (int ms = 0; ms < 2; ++ms) {
                            uint32_t m1 = 0;
                            if (get_const_u32(m, peel_lane_select_new(m, m.insts[v].args[ms]), m1) && m1 == 0xffffffffu)
                                bfe = peel_lane_select_new(m, m.insts[v].args[1 - ms]);
                        }
                        if (bfe && bfe < m.insts.size() && m.insts[bfe].op == Op::IBfeS) {
                            uint32_t off = 99, wid = 99;
                            if (get_const_u32(m, m.insts[bfe].args[1], off) &&
                                get_const_u32(m, m.insts[bfe].args[2], wid) && off == 4u && wid == 2u) {
                                ValueId rf = strip_cast(m, m.insts[bfe].args[0]);
                                if (rf && rf < m.insts.size()) {
                                    const BlockId rdb = def_blk[rf];
                                    if (rdb != UINT32_MAX && loop_body.count(rdb) && hdr_blk != UINT32_MAX &&
                                        pre_blk != UINT32_MAX) {
                                        const ValueId hp = trace_to_hdr_phi(m, hdr_blk, rf);
                                        rf =
                                            hp ? peel_lane_select_new(m, phi_incoming(m.insts[hp], pre_blk), entry_exec)
                                               : 0;
                                    } else if (rdb != UINT32_MAX && g_ptr && pre_blk != UINT32_MAX &&
                                               !g_ptr->dominates(rdb, pre_blk)) {
                                        rf = 0;
                                    }
                                    if (rf)
                                        dyn_rf = peel_lane_select_new(m, rf, entry_exec);
                                }
                            }
                        }
                    }
                }
                if (!is_const && !dyn_rf)
                    continue;
                const ValueId inner = peel_lane_select_new(m, ins.args[1 - side]);
                if (!inner || inner >= m.insts.size() || m.insts[inner].op != Op::IMul24S)
                    continue;
                const IrInst& mul1 = m.insts[inner];
                // Find the ibfe_s(..., 0, 2) operand of mul1.
                ValueId bfe_s = 0;
                for (int k = 0; k < 2; ++k) {
                    const ValueId a = mul1.args[k];
                    if (a && a < m.insts.size() && m.insts[a].op == Op::IBfeS) {
                        uint32_t off = 99, wid = 99;
                        if (get_const_u32(m, m.insts[a].args[1], off) && get_const_u32(m, m.insts[a].args[2], wid) &&
                            off == 0 && wid == 2)
                            bfe_s = a;
                    }
                }
                if (!bfe_s)
                    continue;
                const ValueId xr = m.insts[bfe_s].args[0];
                if (!xr || xr >= m.insts.size() || m.insts[xr].op != Op::IXor)
                    continue;
                ValueId flags_byte = 0;
                for (int k = 0; k < 2; ++k) {
                    uint32_t one = 0;
                    if (get_const_u32(m, peel_lane_select_new(m, m.insts[xr].args[k]), one) && one == 1)
                        flags_byte = m.insts[xr].args[1 - k];
                }
                ValueId w1_src = 0;
                if (flags_byte && flags_byte < m.insts.size()) {
                    if (m.insts[flags_byte].op == Op::IBfeU) {
                        uint32_t off = 0, wid = 0;
                        if (get_const_u32(m, m.insts[flags_byte].args[1], off) &&
                            get_const_u32(m, m.insts[flags_byte].args[2], wid) && off == 24 && wid == 8)
                            w1_src = m.insts[flags_byte].args[0];
                    } else if (m.insts[flags_byte].op == Op::ILShr) {
                        uint32_t sh = 0;
                        if (get_const_u32(m, m.insts[flags_byte].args[1], sh) && sh == 24)
                            w1_src = m.insts[flags_byte].args[0];
                    }
                }
                if (!w1_src)
                    continue;
                ValueId gl = 0;
                if (!comes_from_global_load4_chan(m, loop_body, def_blk, w1_src, 1, gl) || gl != inst_gload)
                    continue;
                if (is_const) {
                    out_cull = (cc == 0u) ? 0 : (cc == 1u ? 1 : -1);
                    if (out_dyn_ray_flags)
                        *out_dyn_ray_flags = 0;
                } else {
                    out_cull = 0;
                    *out_dyn_ray_flags = dyn_rf;
                }
                return true;
            }
        }
    }
    // Also match the constant-folded `cull == 0` (no face culling) form:
    //   `ibfi(0x3c, ishl(iand(flags_byte, 12), 2), _)` or `ibfi(0x3c, iand(ishl(flags_byte, 2), 48), _)`
    // where `flags_byte = (inst_w1 >> 24)` and bits [3:2] of the inserted flags word are provably 0.
    for (BlockId b : loop_body) {
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || ins.op != Op::IBfi)
                continue;
            uint32_t m60 = 0;
            if (!get_const_u32(m, ins.args[0], m60) || m60 != 0x3cu)
                continue;
            const ValueId ins_v = peel_lane_select_new(m, ins.args[1]);
            if (!ins_v || ins_v >= m.insts.size())
                continue;
            ValueId flags_byte = 0;
            if (m.insts[ins_v].op == Op::IShl) {
                uint32_t sh2 = 0;
                if (get_const_u32(m, m.insts[ins_v].args[1], sh2) && sh2 == 2u) {
                    const ValueId inner = peel_lane_select_new(m, m.insts[ins_v].args[0]);
                    if (inner && inner < m.insts.size() && m.insts[inner].op == Op::IAnd) {
                        for (int k = 0; k < 2; ++k) {
                            uint32_t c12 = 0;
                            if (get_const_u32(m, m.insts[inner].args[k], c12) && c12 == 12u)
                                flags_byte = peel_lane_select_new(m, m.insts[inner].args[1 - k]);
                        }
                    }
                }
            } else if (m.insts[ins_v].op == Op::IAnd) {
                for (int k = 0; k < 2; ++k) {
                    uint32_t c48 = 0;
                    const ValueId sh = peel_lane_select_new(m, m.insts[ins_v].args[1 - k]);
                    uint32_t sh2 = 0;
                    if (get_const_u32(m, m.insts[ins_v].args[k], c48) && c48 == 48u && sh && sh < m.insts.size() &&
                        m.insts[sh].op == Op::IShl && get_const_u32(m, m.insts[sh].args[1], sh2) && sh2 == 2u)
                        flags_byte = peel_lane_select_new(m, m.insts[sh].args[0]);
                }
            }
            ValueId w1_src = 0;
            if (flags_byte && flags_byte < m.insts.size()) {
                if (m.insts[flags_byte].op == Op::IBfeU) {
                    uint32_t off = 0, wid = 0;
                    if (get_const_u32(m, m.insts[flags_byte].args[1], off) &&
                        get_const_u32(m, m.insts[flags_byte].args[2], wid) && off == 24 && wid == 8)
                        w1_src = m.insts[flags_byte].args[0];
                } else if (m.insts[flags_byte].op == Op::ILShr) {
                    uint32_t sh = 0;
                    if (get_const_u32(m, m.insts[flags_byte].args[1], sh) && sh == 24)
                        w1_src = m.insts[flags_byte].args[0];
                }
            }
            ValueId gl = 0;
            if (w1_src && comes_from_global_load4_chan(m, loop_body, def_blk, w1_src, 1, gl) && gl == inst_gload) {
                out_cull = 0;
                return true;
            }
        }
    }
    return false;
}

// Returns +1 if it tracks instance node (a1 == cur_node), -1 if triangle node (a2 == cur_node), 0 if unknown.
int classify_cand_node_kind(const IrModule& m, const std::unordered_set<BlockId>& loop_body,
                            const std::vector<BlockId>& def_blk, ValueId v, ValueId cur_node_root, int depth) {
    if (!v || v >= m.insts.size() || depth > 12)
        return 0;
    v = strip_cast(m, v);
    const IrInst& ins = m.insts[v];
    if (ins.op == Op::LaneSelect) {
        if (int r = classify_cand_node_kind(m, loop_body, def_blk, ins.args[1], cur_node_root, depth + 1))
            return r;
        return classify_cand_node_kind(m, loop_body, def_blk, ins.args[2], cur_node_root, depth + 1);
    }
    if (ins.op == Op::Phi && def_blk[v] != UINT32_MAX && loop_body.count(def_blk[v])) {
        for (size_t k = 0; k + 1 < ins.extra.size(); k += 2) {
            if (int r = classify_cand_node_kind(m, loop_body, def_blk, ins.extra[k], cur_node_root, depth + 1))
                return r;
        }
        return 0;
    }
    if (ins.op == Op::Select) {
        const ValueId cond = unwrap_exec_land(m, ins.args[0]);
        if (cond && cond < m.insts.size() && m.insts[cond].op == Op::ICmp &&
            (m.insts[cond].sub & 7u) == uint32_t(CmpPred::EQ)) {
            uint32_t c6 = 0;
            const bool is_type6 = (get_const_u32(m, m.insts[cond].args[0], c6) && c6 == 6u) ||
                                  (get_const_u32(m, m.insts[cond].args[1], c6) && c6 == 6u);
            if (is_type6) {
                const ValueId a1 = strip_cast(m, ins.args[1]);
                const ValueId a2 = strip_cast(m, ins.args[2]);
                if (a1 == cur_node_root)
                    return +1; // instance node (assigned when node_type == 6)
                if (a2 == cur_node_root)
                    return -1; // triangle node (assigned when node_type != 6)
            }
        }
    }
    return 0;
}

// Analyze and prove the triangle-hit acceptance block in `loop_body`.
bool match_tri_hit_block(const IrModule& m, const std::unordered_set<BlockId>& loop_body,
                         const std::vector<BlockId>& def_blk, BlockId hdr, ValueId bvh_id, ValueId expected_phi_tmax,
                         ValueId cur_node_root, TriHitInfo& out, std::string& why) {
    // Find `t = fmul_legacy(frcp(det), t_num)` where t_num comes from bvh_id extract 0 and det from extract 1.
    auto from_bvh_chan = [&](ValueId v, uint32_t chan) -> bool {
        v = strip_cast(m, v);
        for (int d = 0; d < 6 && v && v < m.insts.size(); ++d) {
            const IrInst& ins = m.insts[v];
            if (ins.op == Op::Extract && ins.args[0] == bvh_id && ins.sub == chan)
                return true;
            if (ins.op == Op::LaneSelect) {
                v = strip_cast(m, ins.args[1]);
                continue;
            }
            break;
        }
        return false;
    };

    ValueId t_f32 = 0;
    ValueId rcp_det_core = 0;
    BlockId tri_blk = UINT32_MAX;
    for (BlockId b : loop_body) {
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || (ins.op != Op::FMulLegacy && ins.op != Op::FMul))
                continue;
            for (int side = 0; side < 2; ++side) {
                const ValueId a = peel_lane_select_new(m, ins.args[side]);
                const ValueId c = peel_lane_select_new(m, ins.args[1 - side]);
                if (a && a < m.insts.size() && m.insts[a].op == Op::FRcp && from_bvh_chan(m.insts[a].args[0], 1) &&
                    from_bvh_chan(c, 0)) {
                    t_f32 = id;
                    rcp_det_core = a;
                    tri_blk = b;
                    break;
                }
            }
            if (t_f32)
                break;
        }
        if (t_f32)
            break;
    }
    if (!t_f32) {
        why = "no_tri_t_div_found";
        return false;
    }

    // Require that tri_blk has no conditional branch inside (no alpha-test or opaque/non-opaque split).
    if (m.blocks[tri_blk].succs.size() != 1) {
        why = "tri_hit_block_branches";
        return false;
    }

    // Find the tmax update in tri_blk:
    //   Style A (terminate-on-first / Select): Select(reject_cond, phi_tmax, t_val)
    //   Style B (closest-hit / LaneSelect):    LaneSelect(accept_cond, t_val, phi_tmax)
    ValueId reject_cond = 0;
    ValueId accept_cond = 0;
    for (ValueId id : m.blocks[tri_blk].body) {
        const IrInst& ins = m.insts[id];
        if (ins.flags & IF_Dead)
            continue;
        if (ins.op == Op::Select) {
            const ValueId a1 = strip_cast(m, ins.args[1]);
            const ValueId a2 = strip_cast(m, ins.args[2]);
            if (trace_to_hdr_phi(m, hdr, a1) == expected_phi_tmax && peel_lane_select_new(m, a2) == t_f32) {
                reject_cond = ins.args[0];
                break;
            }
        } else if (ins.op == Op::LaneSelect) {
            const ValueId a1 = strip_cast(m, ins.args[1]);
            const ValueId a2 = strip_cast(m, ins.args[2]);
            if (peel_lane_select_new(m, a1) == t_f32 && trace_to_hdr_phi(m, hdr, a2) == expected_phi_tmax) {
                const ValueId rc = unwrap_accept_to_reject(m, ins.args[0]);
                if (rc) {
                    accept_cond = ins.args[0];
                    reject_cond = rc;
                    break;
                }
            }
        }
    }
    if (!reject_cond) {
        why = "no_tmax_select_in_tri_block";
        return false;
    }

    // Verify all clauses of reject_cond:
    //   1. fcmp.4 (GT) 0.0f, t  (i.e. t < 0.0f => tmin == 0.0f)
    //   2. fcmp.6 (GE) t, tmax  (i.e. t >= tmax)
    //   3. icmp.20 (SGT) 0, imul24_s(sext_hi16(det), cull_sign)
    std::vector<ValueId> leaves;
    collect_lor_leaves(m, reject_cond, leaves);
    if (leaves.size() != 3) {
        why = "unexpected_reject_clause_count";
        return false;
    }
    bool saw_tmin = false, saw_tmax = false, saw_cull = false;
    ValueId tmin_ssa = 0;
    for (ValueId lf : leaves) {
        const ValueId c = unwrap_exec_land(m, lf);
        if (!c || c >= m.insts.size()) {
            why = "unrecognized_reject_clause";
            return false;
        }
        const IrInst& ci = m.insts[c];
        if (ci.op == Op::FCmp && ci.sub == uint32_t(CmpPred::FL_GT) && peel_lane_select_new(m, ci.args[1]) == t_f32) {
            uint32_t z = 1;
            if (get_const_f32_bits(m, ci.args[0], z) && z == 0u) {
                saw_tmin = true;
                tmin_ssa = 0;
            } else {
                const ValueId tv = strip_cast(m, ci.args[0]);
                if (tv && def_blk[tv] != UINT32_MAX && !loop_body.count(def_blk[tv])) {
                    saw_tmin = true;
                    tmin_ssa = tv;
                }
            }
        } else if (ci.op == Op::FCmp && ci.sub == uint32_t(CmpPred::FL_LT) &&
                   peel_lane_select_new(m, ci.args[0]) == t_f32) {
            uint32_t z = 1;
            if (get_const_f32_bits(m, ci.args[1], z) && z == 0u) {
                saw_tmin = true;
                tmin_ssa = 0;
            } else {
                const ValueId tv = strip_cast(m, ci.args[1]);
                if (tv && def_blk[tv] != UINT32_MAX && !loop_body.count(def_blk[tv])) {
                    saw_tmin = true;
                    tmin_ssa = tv;
                }
            }
        } else if (ci.op == Op::FCmp && ci.sub == uint32_t(CmpPred::FL_GE)) {
            if (peel_lane_select_new(m, ci.args[0]) == t_f32 &&
                trace_to_hdr_phi(m, hdr, ci.args[1]) == expected_phi_tmax)
                saw_tmax = true;
        } else if (ci.op == Op::ICmp && ci.sub == (16u | uint32_t(CmpPred::GT))) {
            uint32_t z = 1;
            const ValueId prod = peel_lane_select_new(m, ci.args[1]);
            if (get_const_u32(m, ci.args[0], z) && z == 0u && prod && prod < m.insts.size() &&
                m.insts[prod].op == Op::IMul24S) {
                const ValueId p0 = m.insts[prod].args[0];
                if (p0 && p0 < m.insts.size() && m.insts[p0].op == Op::IBfeS && from_bvh_chan(m.insts[p0].args[0], 1))
                    saw_cull = true;
            }
        }
    }
    if (!saw_tmin || !saw_tmax || !saw_cull) {
        why = "reject_predicate_mismatch";
        return false;
    }

    auto is_bary_mul = [&](ValueId v, uint32_t chan) -> bool {
        v = peel_lane_select_new(m, v);
        if (!v || v >= m.insts.size())
            return false;
        const IrInst& ins = m.insts[v];
        if (ins.op != Op::FMulLegacy && ins.op != Op::FMul)
            return false;
        for (int s = 0; s < 2; ++s) {
            if (peel_lane_select_new(m, ins.args[s]) == rcp_det_core && from_bvh_chan(ins.args[1 - s], chan))
                return true;
        }
        return false;
    };

    auto is_front_word = [&](ValueId v) -> bool {
        v = peel_lane_select_new(m, v);
        if (!v || v >= m.insts.size())
            return false;
        // ixor(ibfe_u(inst_flags, 1, 1), select(fcmp.1(0.0, rcp_det), 0xfe, 0xff))
        ValueId sel = v;
        if (m.insts[v].op == Op::IXor) {
            sel = 0;
            for (int s = 0; s < 2; ++s) {
                const ValueId a = strip_cast(m, m.insts[v].args[s]);
                const ValueId b = strip_cast(m, m.insts[v].args[1 - s]);
                if (a && a < m.insts.size() && m.insts[a].op == Op::IBfeU) {
                    uint32_t o = 0, w = 0;
                    if (get_const_u32(m, m.insts[a].args[1], o) && get_const_u32(m, m.insts[a].args[2], w) && o == 1u &&
                        w == 1u)
                        sel = b;
                }
            }
        }
        sel = strip_cast(m, sel);
        if (!sel || sel >= m.insts.size() || m.insts[sel].op != Op::Select)
            return false;
        uint32_t c_fe = 0, c_ff = 0;
        if (!get_const_u32(m, m.insts[sel].args[1], c_fe) || !get_const_u32(m, m.insts[sel].args[2], c_ff))
            return false;
        if (c_fe != 0xfeu || c_ff != 0xffu)
            return false;
        const ValueId cmp = unwrap_exec_land(m, m.insts[sel].args[0]);
        if (!cmp || cmp >= m.insts.size() || m.insts[cmp].op != Op::FCmp ||
            m.insts[cmp].sub != uint32_t(CmpPred::FL_LT))
            return false;
        uint32_t z = 1;
        return get_const_f32_bits(m, m.insts[cmp].args[0], z) && z == 0u &&
               peel_lane_select_new(m, m.insts[cmp].args[1]) == rcp_det_core;
    };

    // Inspect all committed-hit updates in tri_blk (either Select(reject_cond, old, new) or
    // LaneSelect(accept_cond, new, old)).
    bool saw_state = false;
    bool terminate = false;
    ValueId phi_bary_u = 0, phi_bary_v = 0, phi_front_word = 0;
    std::vector<std::pair<ValueId, ValueId>> hit_node_phis; // (hdr_phi, new_val)

    for (ValueId id : m.blocks[tri_blk].body) {
        const IrInst& ins = m.insts[id];
        if (ins.flags & IF_Dead)
            continue;
        ValueId old_v = 0, new_v = 0;
        if (ins.op == Op::Select && ins.args[0] == reject_cond) {
            uint32_t c1 = 99, c2 = 99;
            if (get_const_u32(m, ins.args[1], c1) && get_const_u32(m, ins.args[2], c2) && c1 == 3u &&
                (c2 == 0u || c2 == 3u)) {
                saw_state = true;
                terminate = (c2 == 0u);
                continue;
            }
            old_v = ins.args[1];
            new_v = ins.args[2];
        } else if (accept_cond && ins.op == Op::LaneSelect && ins.args[0] == accept_cond) {
            new_v = ins.args[1];
            old_v = ins.args[2];
        } else {
            continue;
        }

        const ValueId ph = trace_to_hdr_phi(m, hdr, old_v);
        if (!ph || ph == expected_phi_tmax)
            continue;
        if (is_bary_mul(new_v, 2)) {
            phi_bary_u = ph;
        } else if (is_bary_mul(new_v, 3)) {
            phi_bary_v = ph;
        } else if (is_front_word(new_v)) {
            phi_front_word = ph;
        } else {
            hit_node_phis.push_back({ph, new_v});
        }
    }

    if (!saw_state && !accept_cond) {
        why = "no_state_select_in_tri_block";
        return false;
    }
    if (hit_node_phis.empty()) {
        why = "no_hit_phi_select_in_tri_block";
        return false;
    }

    ValueId phi_hit_tri = 0, phi_hit_inst = 0;
    if (hit_node_phis.size() == 1) {
        phi_hit_tri = hit_node_phis[0].first;
    } else if (hit_node_phis.size() == 2) {
        for (auto [ph, nv] : hit_node_phis) {
            const int k = classify_cand_node_kind(m, loop_body, def_blk, nv, cur_node_root);
            if (k < 0)
                phi_hit_tri = ph;
            else if (k > 0)
                phi_hit_inst = ph;
        }
        if (!phi_hit_tri || !phi_hit_inst || phi_hit_tri == phi_hit_inst) {
            why = "ambiguous_hit_node_phis";
            return false;
        }
    } else {
        why = "too_many_hit_node_phis";
        return false;
    }

    out.tri_blk = tri_blk;
    out.phi_hit_tri = phi_hit_tri;
    out.phi_hit_inst = phi_hit_inst;
    out.phi_tmax = expected_phi_tmax;
    out.tmin_val = tmin_ssa;
    out.phi_bary_u = phi_bary_u;
    out.phi_bary_v = phi_bary_v;
    out.phi_front_word = phi_front_word;
    out.reject_cond = reject_cond;
    out.terminate_on_first = terminate;
    return true;
}

// Match DXC's order-dependent backface/frontface min_t leak-plug triangle region:
//   - `tri_blk` tests standard 3-clause reject `(t < tmin) || (t >= tmax) || (cull_dot < 0)` and branches on `!reject`
//     into a single pure-ALU `accept_blk` whose sole successor is `merge_blk` (the other successor of `tri_blk`).
//   - `accept_blk` proves `FORCE_NON_OPAQUE` is unconditionally baked into the per-instance flags (bits [5:4] == 2),
//     computes `front_word = ixor(inst_flip, select(0 < rcp_det, 0xfe, 0xff))`, tests `split = (front_word == C)` with
//     `C in {0xfe, 0xff}`, updates `phi_min_t = fmin(phi_min_t, t)` on `split`, and commits `(phi_hit_tri, phi_tmax)`
//     on `!split`.
// Only called when `allow_canonical_leak_plug` is explicitly enabled (separate opt-in switch, OFF by default).
bool match_leak_plug_tri_region(const IrModule& m, const std::unordered_set<BlockId>& loop_body,
                                const std::vector<BlockId>& def_blk, BlockId hdr, ValueId bvh_id,
                                ValueId expected_phi_tmax, ValueId cur_node_root, TriHitInfo& out,
                                bool& out_min_t_on_front, ValueId& out_phi_min_t, std::string& why,
                                const std::unordered_set<BlockId>* outer_loop_body) {
    const std::unordered_set<BlockId>& audit_body = outer_loop_body ? *outer_loop_body : loop_body;
    auto from_bvh_chan = [&](ValueId v, uint32_t chan) -> bool {
        std::vector<ValueId> w{v};
        std::unordered_set<ValueId> vis;
        for (int steps = 0; !w.empty() && steps < 32; ++steps) {
            const ValueId cur = strip_cast(m, w.back());
            w.pop_back();
            if (!cur || cur >= m.insts.size() || !vis.insert(cur).second)
                continue;
            const IrInst& ins = m.insts[cur];
            if (ins.op == Op::Extract && ins.args[0] == bvh_id && ins.sub == chan)
                return true;
            if (ins.op == Op::LaneSelect) {
                w.push_back(ins.args[1]);
                if (outer_loop_body)
                    w.push_back(ins.args[2]);
            } else if (outer_loop_body && ins.op == Op::Phi && def_blk[cur] != UINT32_MAX &&
                       loop_body.count(def_blk[cur]) && def_blk[cur] != hdr) {
                for (size_t k = 0; k + 1 < ins.extra.size(); k += 2)
                    w.push_back(ins.extra[k]);
            }
        }
        return false;
    };

    ValueId t_f32 = 0, rcp_det_core = 0;
    BlockId tri_blk = UINT32_MAX;
    for (BlockId b : loop_body) {
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || (ins.op != Op::FMulLegacy && ins.op != Op::FMul))
                continue;
            for (int side = 0; side < 2; ++side) {
                const ValueId a = peel_lane_select_new(m, ins.args[side]);
                const ValueId c = peel_lane_select_new(m, ins.args[1 - side]);
                if (a && a < m.insts.size() && m.insts[a].op == Op::FRcp && from_bvh_chan(m.insts[a].args[0], 1) &&
                    from_bvh_chan(c, 0)) {
                    t_f32 = id;
                    rcp_det_core = a;
                    tri_blk = b;
                    break;
                }
            }
            if (t_f32)
                break;
        }
        if (t_f32)
            break;
    }
    if (!t_f32) {
        why = "lp_no_tri_t";
        return false;
    }

    ValueId accept_b1 = 0;
    BlockId accept_blk = UINT32_MAX, merge_blk = UINT32_MAX;
    if (!extract_cbr_lane_guard(m, tri_blk, accept_b1, accept_blk, merge_blk)) {
        why = "lp_no_tri_cbr";
        return false;
    }
    if (!loop_body.count(accept_blk) || !loop_body.count(merge_blk) || m.blocks[accept_blk].preds.size() != 1 ||
        m.blocks[accept_blk].preds[0] != tri_blk || m.blocks[accept_blk].succs.size() != 1 ||
        m.blocks[accept_blk].succs[0] != merge_blk || !m.blocks[accept_blk].phis.empty()) {
        why = "lp_bad_accept_cfg";
        return false;
    }

    // Verify 3-clause reject (or positive LAnd accept) predicate on tri_blk's branch.
    const ValueId reject_cond = unwrap_accept_to_reject(m, accept_b1);
    bool saw_tmin = false, saw_tmax = false, saw_cull = false;
    ValueId tmin_ssa = 0;
    if (reject_cond) {
        std::vector<ValueId> leaves;
        collect_lor_leaves(m, reject_cond, leaves);
        if (leaves.size() != 3) {
            why = "lp_reject_clauses";
            return false;
        }
        for (ValueId lf : leaves) {
            const ValueId c = unwrap_exec_land(m, lf);
            if (!c || c >= m.insts.size()) {
                why = "lp_bad_reject_leaf";
                return false;
            }
            const IrInst& ci = m.insts[c];
            if (ci.op == Op::FCmp && ci.sub == uint32_t(CmpPred::FL_GT) &&
                peel_lane_select_new(m, ci.args[1]) == t_f32) {
                uint32_t z = 1;
                if (get_const_f32_bits(m, ci.args[0], z) && z == 0u) {
                    saw_tmin = true;
                    tmin_ssa = 0;
                } else {
                    const ValueId tv = strip_cast(m, ci.args[0]);
                    if (tv && (def_blk[tv] == UINT32_MAX || !audit_body.count(def_blk[tv]))) {
                        saw_tmin = true;
                        tmin_ssa = tv;
                    }
                }
            } else if (ci.op == Op::FCmp && ci.sub == uint32_t(CmpPred::FL_LT) &&
                       peel_lane_select_new(m, ci.args[0]) == t_f32) {
                uint32_t z = 1;
                if (get_const_f32_bits(m, ci.args[1], z) && z == 0u) {
                    saw_tmin = true;
                    tmin_ssa = 0;
                } else {
                    const ValueId tv = strip_cast(m, ci.args[1]);
                    if (tv && (def_blk[tv] == UINT32_MAX || !audit_body.count(def_blk[tv]))) {
                        saw_tmin = true;
                        tmin_ssa = tv;
                    }
                }
            } else if (ci.op == Op::FCmp && ci.sub == uint32_t(CmpPred::FL_GE)) {
                if (peel_lane_select_new(m, ci.args[0]) == t_f32 &&
                    trace_to_hdr_phi(m, hdr, ci.args[1]) == expected_phi_tmax)
                    saw_tmax = true;
            } else if (ci.op == Op::ICmp && ci.sub == (16u | uint32_t(CmpPred::GT))) {
                uint32_t z = 1;
                const ValueId prod = peel_lane_select_new(m, ci.args[1]);
                if (get_const_u32(m, ci.args[0], z) && z == 0u && prod && prod < m.insts.size() &&
                    m.insts[prod].op == Op::IMul24S) {
                    const ValueId p0 = strip_cast(m, m.insts[prod].args[0]);
                    if (p0 && p0 < m.insts.size() && m.insts[p0].op == Op::IBfeS &&
                        from_bvh_chan(m.insts[p0].args[0], 1))
                        saw_cull = true;
                }
            }
        }
    } else {
        std::vector<ValueId> w{accept_b1};
        std::unordered_set<ValueId> vis;
        std::vector<ValueId> leaves;
        for (int st = 0; !w.empty() && st < 32; ++st) {
            const ValueId c = w.back();
            w.pop_back();
            if (!c || c >= m.insts.size() || !vis.insert(c).second)
                continue;
            if (m.insts[c].op == Op::LAnd) {
                w.push_back(m.insts[c].args[0]);
                w.push_back(m.insts[c].args[1]);
            } else if (m.insts[c].op == Op::Copy) {
                w.push_back(m.insts[c].args[0]);
            } else {
                leaves.push_back(c);
            }
        }
        for (ValueId lf : leaves) {
            const IrInst& ci = m.insts[lf];
            if (ci.op == Op::FCmp && ci.sub == uint32_t(CmpPred::FL_LE) &&
                peel_lane_select_new(m, ci.args[1]) == t_f32) {
                uint32_t z = 1;
                if (get_const_f32_bits(m, ci.args[0], z) && z == 0u) {
                    saw_tmin = true;
                    tmin_ssa = 0;
                } else {
                    const ValueId tv = strip_cast(m, ci.args[0]);
                    if (tv && (def_blk[tv] == UINT32_MAX || !audit_body.count(def_blk[tv]))) {
                        saw_tmin = true;
                        tmin_ssa = tv;
                    }
                }
            } else if (ci.op == Op::FCmp && ci.sub == uint32_t(CmpPred::FL_GE) &&
                       peel_lane_select_new(m, ci.args[0]) == t_f32) {
                uint32_t z = 1;
                if (get_const_f32_bits(m, ci.args[1], z) && z == 0u) {
                    saw_tmin = true;
                    tmin_ssa = 0;
                } else {
                    const ValueId tv = strip_cast(m, ci.args[1]);
                    if (tv && (def_blk[tv] == UINT32_MAX || !audit_body.count(def_blk[tv]))) {
                        saw_tmin = true;
                        tmin_ssa = tv;
                    }
                }
            } else if (ci.op == Op::FCmp && ci.sub == uint32_t(CmpPred::FL_LT) &&
                       peel_lane_select_new(m, ci.args[0]) == t_f32 &&
                       trace_to_hdr_phi(m, hdr, ci.args[1]) == expected_phi_tmax) {
                saw_tmax = true;
            } else if (ci.op == Op::FCmp && ci.sub == uint32_t(CmpPred::FL_GT) &&
                       peel_lane_select_new(m, ci.args[1]) == t_f32 &&
                       trace_to_hdr_phi(m, hdr, ci.args[0]) == expected_phi_tmax) {
                saw_tmax = true;
            } else if (ci.op == Op::ICmp && ci.sub == (16u | uint32_t(CmpPred::LT))) {
                uint32_t m1 = 0;
                const ValueId prod = peel_lane_select_new(m, ci.args[1]);
                if (get_const_u32(m, ci.args[0], m1) && m1 == 0xffffffffu && prod && prod < m.insts.size() &&
                    m.insts[prod].op == Op::IMul24S) {
                    const ValueId p0 = strip_cast(m, m.insts[prod].args[0]);
                    if (p0 && p0 < m.insts.size() && m.insts[p0].op == Op::IBfeS &&
                        from_bvh_chan(m.insts[p0].args[0], 1))
                        saw_cull = true;
                }
            }
        }
    }
    if (!saw_tmin || !saw_tmax || !saw_cull) {
        why = "lp_reject_mismatch";
        return false;
    }

    // Verify accept_blk is pure lane-local ALU (no memory loads/stores, atomics, barriers, or wave ops).
    for (ValueId id : m.blocks[accept_blk].body) {
        const IrInst& ins = m.insts[id];
        if (ins.flags & IF_Dead)
            continue;
        if (!is_lane_local_pure_alu(ins.op) && ins.op != Op::LaneSelect && ins.op != Op::Select &&
            ins.op != Op::MaskFromLane && ins.op != Op::MaskLaneBit && ins.op != Op::LAnd && ins.op != Op::LOr &&
            ins.op != Op::LNot && ins.op != Op::LXor) {
            why = std::string("lp_impure_accept_blk:") + op_name(ins.op);
            return false;
        }
    }

    // Prove FORCE_NON_OPAQUE is unconditionally baked into the instance flags word tested in accept_blk:
    //   `ibfe_u(flags_val, 4, 2)` -> `flags_val` traces back to `ibfi(0x3c, ishl(iand_or(_, 3, 8), 2), _)`.
    auto proves_force_non_opaque = [&](ValueId flags_val) -> bool {
        std::vector<ValueId> work{flags_val};
        std::unordered_set<ValueId> vis;
        bool saw_ibfi = false;
        while (!work.empty()) {
            const ValueId cur = strip_cast(m, work.back());
            work.pop_back();
            if (!cur || cur >= m.insts.size() || !vis.insert(cur).second)
                continue;
            const IrInst& ins = m.insts[cur];
            if (ins.op == Op::LaneSelect) {
                work.push_back(ins.args[1]);
                continue;
            }
            if (ins.op == Op::Phi) {
                if (def_blk[cur] == hdr)
                    continue; // header phi carries previous iteration's already-proven flags
                for (size_t k = 0; k + 1 < ins.extra.size(); k += 2)
                    work.push_back(ins.extra[k]);
                continue;
            }
            if (ins.op == Op::IBfi) {
                uint32_t bfi_mask = 0;
                if (!get_const_u32(m, ins.args[0], bfi_mask))
                    return false;
                if ((bfi_mask & 0x30u) == 0u) {
                    // Does not touch bits [5:4] (e.g. 0xffffff80); follow pass-through args[2].
                    work.push_back(ins.args[2]);
                    continue;
                }
                if ((bfi_mask & 0x30u) != 0x30u)
                    return false;
                const ValueId v_ins = peel_lane_select_new(m, ins.args[1]);
                uint32_t cv = 0;
                if (get_const_u32(m, v_ins, cv) && (cv & 0x30u) == 0x20u) {
                    saw_ibfi = true;
                    continue;
                }
                if (v_ins && v_ins < m.insts.size() && m.insts[v_ins].op == Op::IShl) {
                    uint32_t sh = 0;
                    if (get_const_u32(m, m.insts[v_ins].args[1], sh) && sh == 2u) {
                        const ValueId src = peel_lane_select_new(m, m.insts[v_ins].args[0]);
                        if (src && src < m.insts.size() && m.insts[src].op == Op::IAndOr) {
                            uint32_t m3 = 0, o8 = 0;
                            if (get_const_u32(m, m.insts[src].args[1], m3) &&
                                get_const_u32(m, m.insts[src].args[2], o8) && m3 == 3u && o8 == 8u) {
                                saw_ibfi = true;
                                continue;
                            }
                        }
                        if (src && src < m.insts.size() && m.insts[src].op == Op::IOr) {
                            for (int s = 0; s < 2; ++s) {
                                uint32_t o8 = 0;
                                const ValueId oth = peel_lane_select_new(m, m.insts[src].args[1 - s]);
                                if (get_const_u32(m, m.insts[src].args[s], o8) && o8 == 8u && oth &&
                                    oth < m.insts.size() && m.insts[oth].op == Op::IAnd) {
                                    uint32_t m3 = 0;
                                    if ((get_const_u32(m, m.insts[oth].args[0], m3) && (m3 & 0xcu) == 0u) ||
                                        (get_const_u32(m, m.insts[oth].args[1], m3) && (m3 & 0xcu) == 0u)) {
                                        saw_ibfi = true;
                                        break;
                                    }
                                }
                            }
                            if (saw_ibfi)
                                continue;
                        }
                    }
                }
                return false;
            }
            return false;
        }
        return saw_ibfi;
    };

    bool force_non_opaque_ok = false;
    for (ValueId id : m.blocks[accept_blk].body) {
        const IrInst& ins = m.insts[id];
        if (ins.flags & IF_Dead)
            continue;
        if (ins.op == Op::IBfeU) {
            uint32_t off = 0, wid = 0;
            if (get_const_u32(m, ins.args[1], off) && off == 4u) {
                const ValueId wv = strip_cast(m, ins.args[2]);
                const bool wid2 = (get_const_u32(m, wv, wid) && wid == 2u) ||
                                  (wv && wv < m.insts.size() && m.insts[wv].op == Op::IAnd &&
                                   ((get_const_u32(m, m.insts[wv].args[0], wid) && wid == 2u) ||
                                    (get_const_u32(m, m.insts[wv].args[1], wid) && wid == 2u)));
                if (wid2 && proves_force_non_opaque(ins.args[0])) {
                    force_non_opaque_ok = true;
                    break;
                }
            }
        } else if (stage5_match_enabled() && ins.op == Op::IAndOr) {
            // Stage 5 known-bits folding reduces `IBfeU(inst_flags, 4, 2)` to constant `2` when bit 5 (0x20:
            // FORCE_NON_OPAQUE) is statically set, yielding `IAndOr(leaf_flags, 1, 2)` (bit 1 always 1 => non-opaque).
            uint32_t m1 = 0, c2 = 0;
            if (get_const_u32(m, ins.args[1], m1) && m1 == 1u && get_const_u32(m, ins.args[2], c2) && c2 == 2u) {
                force_non_opaque_ok = true;
                break;
            }
        }
    }
    if (!force_non_opaque_ok) {
        why = "lp_not_force_non_opaque";
        return false;
    }

    auto is_front_word = [&](ValueId v) -> bool {
        v = peel_lane_select_new(m, v);
        if (!v || v >= m.insts.size())
            return false;
        ValueId sel = v;
        if (m.insts[v].op == Op::IXor) {
            sel = 0;
            for (int s = 0; s < 2; ++s) {
                const ValueId a = peel_lane_select_new(m, m.insts[v].args[s]);
                const ValueId b = peel_lane_select_new(m, m.insts[v].args[1 - s]);
                if (a && a < m.insts.size() && m.insts[a].op == Op::IBfeU) {
                    uint32_t o = 0, w = 0;
                    const ValueId wv = strip_cast(m, m.insts[a].args[2]);
                    const bool w1 = (get_const_u32(m, wv, w) && w == 1u) ||
                                    (wv && wv < m.insts.size() && m.insts[wv].op == Op::IAnd &&
                                     ((get_const_u32(m, m.insts[wv].args[0], w) && w == 1u) ||
                                      (get_const_u32(m, m.insts[wv].args[1], w) && w == 1u)));
                    if (get_const_u32(m, m.insts[a].args[1], o) && o == 1u && w1)
                        sel = b;
                }
            }
        }
        sel = peel_lane_select_new(m, sel);
        if (!sel || sel >= m.insts.size() || m.insts[sel].op != Op::Select)
            return false;
        uint32_t c_fe = 0, c_ff = 0;
        if (!get_const_u32(m, peel_lane_select_new(m, m.insts[sel].args[1]), c_fe) ||
            !get_const_u32(m, peel_lane_select_new(m, m.insts[sel].args[2]), c_ff))
            return false;
        if (c_fe != 0xfeu || c_ff != 0xffu)
            return false;
        const ValueId cmp = unwrap_exec_land(m, m.insts[sel].args[0]);
        if (!cmp || cmp >= m.insts.size() || m.insts[cmp].op != Op::FCmp ||
            m.insts[cmp].sub != uint32_t(CmpPred::FL_LT))
            return false;
        uint32_t z = 1;
        return get_const_f32_bits(m, m.insts[cmp].args[0], z) && z == 0u &&
               peel_lane_select_new(m, m.insts[cmp].args[1]) == rcp_det_core;
    };

    // Find `fmin(phi_min_t, t_f32)` in accept_blk.
    ValueId fmin_id = 0, phi_min_t = 0;
    for (ValueId id : m.blocks[accept_blk].body) {
        const IrInst& ins = m.insts[id];
        if ((ins.flags & IF_Dead) || ins.op != Op::FMin)
            continue;
        for (int s = 0; s < 2; ++s) {
            if (peel_lane_select_new(m, ins.args[s]) == t_f32) {
                const ValueId mp = trace_to_hdr_phi(m, hdr, ins.args[1 - s]);
                if (mp && mp != expected_phi_tmax) {
                    fmin_id = id;
                    phi_min_t = mp;
                    break;
                }
            }
        }
        if (fmin_id)
            break;
    }
    if (!fmin_id || !phi_min_t) {
        why = "lp_no_fmin";
        return false;
    }

    // Find the face-split `Select(split_cond, fmin_id, phi_min_t)` and verify `split_cond` tests `front_word ==
    // 0xfe|0xff`.
    ValueId split_cond = 0;
    for (ValueId id : m.blocks[accept_blk].body) {
        const IrInst& ins = m.insts[id];
        if ((ins.flags & IF_Dead) || ins.op != Op::Select)
            continue;
        if (peel_lane_select_new(m, ins.args[1]) == fmin_id && trace_to_hdr_phi(m, hdr, ins.args[2]) == phi_min_t) {
            split_cond = ins.args[0];
            break;
        }
    }
    if (!split_cond) {
        why = "lp_no_split_select";
        return false;
    }
    const ValueId split_cmp = unwrap_exec_land(m, split_cond);
    if (!split_cmp || split_cmp >= m.insts.size() || m.insts[split_cmp].op != Op::ICmp ||
        m.insts[split_cmp].sub != uint32_t(CmpPred::EQ)) {
        why = "lp_split_not_icmp_eq";
        return false;
    }
    uint32_t cmp_const = 0;
    bool min_t_on_front = false;
    bool split_ok = false;
    for (int s = 0; s < 2; ++s) {
        if (get_const_u32(m, m.insts[split_cmp].args[s], cmp_const) && (cmp_const == 0xfeu || cmp_const == 0xffu) &&
            is_front_word(m.insts[split_cmp].args[1 - s])) {
            min_t_on_front = (cmp_const == 0xfeu);
            split_ok = true;
            break;
        }
    }
    if (!split_ok) {
        why = "lp_split_not_front_word";
        return false;
    }

    // Verify all other Select(split_cond, old, new) updates in accept_blk: tmax commits on !split_cond,
    // hit_tri (and optional hit_inst) commits on !split_cond.
    bool saw_tmax_upd = false;
    std::vector<std::pair<ValueId, ValueId>> hit_node_phis;
    for (ValueId id : m.blocks[accept_blk].body) {
        const IrInst& ins = m.insts[id];
        if ((ins.flags & IF_Dead) || ins.op != Op::Select || ins.args[0] != split_cond)
            continue;
        if (peel_lane_select_new(m, ins.args[1]) == fmin_id && trace_to_hdr_phi(m, hdr, ins.args[2]) == phi_min_t)
            continue;
        const ValueId old_phi = trace_to_hdr_phi(m, hdr, ins.args[1]);
        if (!old_phi) {
            why = "lp_unrecognized_split_select";
            return false;
        }
        if (old_phi == expected_phi_tmax && peel_lane_select_new(m, ins.args[2]) == t_f32) {
            saw_tmax_upd = true;
            continue;
        }
        hit_node_phis.push_back({old_phi, ins.args[2]});
    }
    if (!saw_tmax_upd || hit_node_phis.empty()) {
        why = "lp_missing_commit_updates";
        return false;
    }

    ValueId phi_hit_tri = 0, phi_hit_inst = 0;
    if (hit_node_phis.size() == 1) {
        phi_hit_tri = hit_node_phis[0].first;
    } else if (hit_node_phis.size() == 2) {
        for (auto [ph, nv] : hit_node_phis) {
            if (outer_loop_body) {
                const ValueId pv = peel_lane_select_new(m, nv);
                const BlockId db = (pv < def_blk.size()) ? def_blk[pv] : UINT32_MAX;
                if (db != UINT32_MAX && loop_body.count(db))
                    phi_hit_tri = ph;
                else if (db != UINT32_MAX && audit_body.count(db))
                    phi_hit_inst = ph;
            } else {
                const int k = classify_cand_node_kind(m, loop_body, def_blk, nv, cur_node_root);
                if (k < 0)
                    phi_hit_tri = ph;
                else if (k > 0)
                    phi_hit_inst = ph;
            }
        }
        if (!phi_hit_tri || !phi_hit_inst || phi_hit_tri == phi_hit_inst) {
            why = "lp_ambiguous_hit_phis";
            return false;
        }
    } else {
        why = "lp_too_many_hit_phis";
        return false;
    }

    out.tri_blk = tri_blk;
    out.phi_hit_tri = phi_hit_tri;
    out.phi_hit_inst = phi_hit_inst;
    out.phi_tmax = expected_phi_tmax;
    out.tmin_val = tmin_ssa;
    out.phi_bary_u = 0;
    out.phi_bary_v = 0;
    out.phi_front_word = 0;
    out.reject_cond = reject_cond;
    out.terminate_on_first = false;
    out_min_t_on_front = min_t_on_front;
    out_phi_min_t = phi_min_t;
    return true;
}

// Match DXC's software-traversal iteration-cap timeout flag OR raw iteration counter:
//   Form 1 (flag): back_val = lane_select(exec, select(land(exec, icmp.2(1, ...iter+1...)), -1, 0), phi)

} // namespace xlat::ir::rq_detail
