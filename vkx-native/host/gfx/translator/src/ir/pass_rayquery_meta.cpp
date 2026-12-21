// BVH4 metadata address matching and dead-set closure for pass_rayquery.
#include "pass_rayquery_internal.h"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>

namespace xlat::ir::rq_detail {

// ===================================================================================================================
// Reusable Xbox BVH4 metadata load matcher (shared by post-loop reads and in-loop candidate tests).
// Matches the 5 hardware-verified metadata load chains derived from (tlas_d0, tlas_d1, inst_node, tri_node):
//   - channel 5: InstanceCustomIndex  = global_load(inst_addr + 0x30) & mask (mask <= 24 bits)
//   - channel 6: InstanceSbtOffset    = global_load(inst_addr + 0x34) & mask (mask <= 24 bits)
//   - channel 7: InstanceId           = global_load(inst_addr + 0x70)
//   - channel 8: GeometryIndex        = global_load(blas_va + tri_off + 0x30) >> 8
//   - channel 9: PrimitiveIndex       = global_load(blas_va + tri_off + (slot < 2 ? 0x34 + 4*slot : 0x34))
// ===================================================================================================================
bool is_const_zero_peeled(const IrModule& m, ValueId v) {
    uint32_t c = 1;
    return get_const_u32(m, peel_lane_select_new(m, v), c) && c == 0u;
}

// Check if `v` equals `tlas_lo = iand(tlas_d0, 0xffffff00)` OR `lo32(ishl64(pack64(tlas_d0, tlas_d1), 8))`
// (or `ior(tlas_lo, imm_off)`).
bool match_tlas_lo_expr(const IrModule& m, ValueId v, ValueId tlas_d0, ValueId tlas_d1, uint32_t& out_imm) {
    v = peel_lane_select_new(m, v);
    if (!v || v >= m.insts.size())
        return false;
    const IrInst& ins = m.insts[v];
    if (ins.op == Op::IOr) {
        for (int s = 0; s < 2; ++s) {
            uint32_t c = 0;
            uint32_t sub_imm = 0;
            if (get_const_u32(m, ins.args[s], c) && c < 0x100u &&
                match_tlas_lo_expr(m, ins.args[1 - s], tlas_d0, tlas_d1, sub_imm) && sub_imm == 0u) {
                out_imm = c;
                return true;
            }
        }
        return false;
    }
    if (ins.op == Op::IAnd) {
        ValueId raw_tlas_d0 = tlas_d0;
        if (tlas_d0 && tlas_d0 < m.insts.size() && m.insts[tlas_d0].op == Op::IAnd) {
            for (int k = 0; k < 2; ++k) {
                uint32_t km = 0;
                if (get_const_u32(m, m.insts[tlas_d0].args[k], km) && km == 0xffffff00u)
                    raw_tlas_d0 = strip_cast(m, m.insts[tlas_d0].args[1 - k]);
            }
        }
        for (int s = 0; s < 2; ++s) {
            uint32_t cm = 0;
            const ValueId arg = strip_cast(m, ins.args[1 - s]);
            if (get_const_u32(m, ins.args[s], cm) && cm == 0xffffff00u && (arg == tlas_d0 || arg == raw_tlas_d0)) {
                out_imm = 0;
                return true;
            }
        }
    }
    if (ins.op == Op::Lo32) {
        const ValueId sh = strip_cast(m, ins.args[0]);
        uint32_t sh8 = 0;
        if (sh && sh < m.insts.size() && m.insts[sh].op == Op::IShl64 && get_const_u32(m, m.insts[sh].args[1], sh8) &&
            sh8 == 8u) {
            const ValueId pk = strip_cast(m, m.insts[sh].args[0]);
            if (pk && pk < m.insts.size() && m.insts[pk].op == Op::Pack64 &&
                peel_lane_select_new(m, m.insts[pk].args[0]) == tlas_d0 &&
                peel_lane_select_new(m, m.insts[pk].args[1]) == tlas_d1) {
                out_imm = 0;
                return true;
            }
        }
    }
    return false;
}

bool match_tlas_hi_expr(const IrModule& m, ValueId v, ValueId tlas_d0, ValueId tlas_d1) {
    v = peel_lane_select_new(m, v);
    if (!v || v >= m.insts.size() || m.insts[v].op != Op::IAnd)
        return false;
    for (int s = 0; s < 2; ++s) {
        uint32_t cm = 0;
        if (!get_const_u32(m, m.insts[v].args[s], cm) || cm != 0xffu)
            continue;
        const ValueId other = peel_lane_select_new(m, m.insts[v].args[1 - s]);
        if (other == tlas_d1)
            return true;
        if (other && other < m.insts.size() && m.insts[other].op == Op::Hi32) {
            const ValueId sh = strip_cast(m, m.insts[other].args[0]);
            uint32_t sh8 = 0;
            if (sh && sh < m.insts.size() && m.insts[sh].op == Op::IShl64 &&
                get_const_u32(m, m.insts[sh].args[1], sh8) && sh8 == 8u) {
                const ValueId pk = strip_cast(m, m.insts[sh].args[0]);
                if (pk && pk < m.insts.size() && m.insts[pk].op == Op::Pack64 &&
                    peel_lane_select_new(m, m.insts[pk].args[0]) == tlas_d0 &&
                    peel_lane_select_new(m, m.insts[pk].args[1]) == tlas_d1)
                    return true;
            }
        }
    }
    return false;
}

// Match `lo32/hi32(ishl64(pack64(ilshr(node_val, 3), 0), 6))`.
bool match_node_off64(const IrModule& m, ValueId v, ValueId want_node, bool want_hi, ValueId gload_exec = 0);
bool b1_disjoint(const IrModule& m, ValueId a, ValueId b);
ValueId peel_disjoint_phi(const IrModule& m, ValueId v, ValueId exec);

bool match_node_off64(const IrModule& m, ValueId v, ValueId want_node, bool want_hi, ValueId gload_exec) {
    v = gload_exec ? peel_disjoint_phi(m, v, gload_exec) : peel_lane_select_new(m, v);
    if (!v || v >= m.insts.size())
        return false;
    const IrInst& ins = m.insts[v];
    if (ins.op != (want_hi ? Op::Hi32 : Op::Lo32))
        return false;
    const ValueId sh = strip_cast(m, ins.args[0]);
    if (!sh || sh >= m.insts.size() || m.insts[sh].op != Op::IShl64)
        return false;
    uint32_t sh6 = 0;
    if (!get_const_u32(m, m.insts[sh].args[1], sh6) || sh6 != 6u)
        return false;
    const ValueId pk = strip_cast(m, m.insts[sh].args[0]);
    if (!pk || pk >= m.insts.size() || m.insts[pk].op != Op::Pack64)
        return false;
    if (!is_const_zero_peeled(m, m.insts[pk].args[1]))
        return false;
    const ValueId shr3 = gload_exec ? peel_disjoint_phi(m, m.insts[pk].args[0], gload_exec)
                                    : peel_lane_select_new(m, m.insts[pk].args[0]);
    if (!shr3 || shr3 >= m.insts.size() || m.insts[shr3].op != Op::ILShr)
        return false;
    uint32_t c3 = 0;
    if (!get_const_u32(m, m.insts[shr3].args[1], c3) || c3 != 3u)
        return false;
    auto peel_src = [&](ValueId n) -> ValueId {
        for (int d = 0; d < 6 && n && n < m.insts.size(); ++d) {
            n = gload_exec ? peel_disjoint_phi(m, n, gload_exec) : peel_lane_select_new(m, n);
            if (n && n < m.insts.size() && m.insts[n].op == Op::ReadFirstLane) {
                n = m.insts[n].args[0];
                continue;
            }
            break;
        }
        return n;
    };
    const ValueId src = peel_src(m.insts[shr3].args[0]);
    const ValueId want_plain = peel_lane_select_new(m, want_node);
    if (src == want_plain)
        return true;
    const ValueId want_peeled = peel_src(want_node);
    return src == want_peeled;
}

// from `exec`, then on every lane satisfying `exec`, `v == v_base` identically!
ValueId peel_disjoint_phi(const IrModule& m, ValueId v, ValueId exec) {
    if (exec) {
        for (int d = 0; d < 6 && v && v < m.insts.size(); ++d) {
            v = strip_cast(m, v);
            if (v && v < m.insts.size() && m.insts[v].op == Op::LaneSelect &&
                b1_disjoint(m, exec, m.insts[v].args[0])) {
                v = m.insts[v].args[2];
                continue;
            }
            break;
        }
    }
    v = peel_lane_select_new(m, v);
    if (!exec || !v || v >= m.insts.size() || m.insts[v].op != Op::Phi || m.insts[v].extra.size() != 4)
        return v;
    for (int s = 0; s < 2; ++s) {
        const ValueId base = m.insts[v].extra[s * 2];
        const ValueId other = m.insts[v].extra[(1 - s) * 2];
        std::vector<ValueId> work{other};
        std::unordered_set<ValueId> vis;
        bool ok = true;
        for (int steps = 0; !work.empty() && ok && steps < 24; ++steps) {
            const ValueId cur = strip_cast(m, work.back());
            work.pop_back();
            if (cur == strip_cast(m, base))
                continue;
            if (!cur || cur >= m.insts.size() || !vis.insert(cur).second)
                continue;
            const IrInst& ci = m.insts[cur];
            if (ci.op == Op::LaneSelect && b1_disjoint(m, exec, ci.args[0])) {
                work.push_back(ci.args[2]);
            } else if (ci.op == Op::Phi && !ci.extra.empty()) {
                for (size_t k = 0; k + 1 < ci.extra.size(); k += 2)
                    work.push_back(ci.extra[k]);
            } else {
                ok = false;
            }
        }
        if (ok && work.empty())
            return peel_lane_select_new(m, base);
    }
    return v;
}

// Match `inst_addr + imm_off` from `(lo, hi)` where `inst_addr = tlas_base + ((hit_inst >> 3) << 6)`,
// or directly from precomputed `(pre_inst_lo, pre_inst_hi)` when provided (each arm separately verified against
// its originating query's `(tlas_d0, tlas_d1, exit_hit_inst)`).
bool match_inst_addr(const IrModule& m, ValueId lo, ValueId hi, ValueId tlas_d0, ValueId tlas_d1, ValueId hit_inst,
                     uint32_t& out_off, ValueId gload_exec, ValueId pre_inst_lo, ValueId pre_inst_hi) {
    lo = peel_disjoint_phi(m, lo, gload_exec);
    hi = peel_disjoint_phi(m, hi, gload_exec);
    if (!lo || !hi || lo >= m.insts.size() || hi >= m.insts.size())
        return false;
    uint32_t post_or = 0;
    if (m.insts[lo].op == Op::IOr) {
        for (int s = 0; s < 2; ++s) {
            uint32_t c = 0;
            if (get_const_u32(m, m.insts[lo].args[s], c) && c < 0x80u) {
                post_or = c;
                lo = peel_disjoint_phi(m, m.insts[lo].args[1 - s], gload_exec);
                break;
            }
        }
    }
    if (pre_inst_lo && pre_inst_hi && lo == peel_lane_select_new(m, pre_inst_lo) &&
        hi == peel_lane_select_new(m, pre_inst_hi)) {
        out_off = post_or;
        return true;
    }
    if (!hit_inst)
        return false;
    if (!lo || lo >= m.insts.size() || m.insts[lo].op != Op::Extract || m.insts[lo].sub != 0)
        return false;
    const ValueId addc = m.insts[lo].args[0];
    if (!addc || addc >= m.insts.size() || m.insts[addc].op != Op::IAddCarry)
        return false;
    uint32_t pre_or = 0;
    bool lo_ok = false;
    for (int s = 0; s < 2; ++s) {
        if (match_node_off64(m, peel_disjoint_phi(m, m.insts[addc].args[s], gload_exec), hit_inst, false, gload_exec) &&
            match_tlas_lo_expr(m, peel_disjoint_phi(m, m.insts[addc].args[1 - s], gload_exec), tlas_d0, tlas_d1,
                               pre_or)) {
            lo_ok = true;
            break;
        }
    }
    if (!lo_ok || (post_or && pre_or))
        return false;
    if (m.insts[hi].op != Op::Extract || m.insts[hi].sub != 0)
        return false;
    const ValueId coci = m.insts[hi].args[0];
    if (!coci || coci >= m.insts.size() || m.insts[coci].op != Op::IAddCoCi)
        return false;
    bool hi_ok = false;
    for (int s = 0; s < 2; ++s) {
        if (match_tlas_hi_expr(m, peel_disjoint_phi(m, m.insts[coci].args[s], gload_exec), tlas_d0, tlas_d1) &&
            match_node_off64(m, peel_disjoint_phi(m, m.insts[coci].args[1 - s], gload_exec), hit_inst, true,
                             gload_exec)) {
            hi_ok = true;
            break;
        }
    }
    if (!hi_ok)
        return false;
    out_off = post_or ? post_or : pre_or;
    return true;
}

// Match `lo32/hi32(ishl64(pack64(extract(global_load(inst_addr + 0x3c), 0), 0), 8))`.
bool match_blas_base64(const IrModule& m, ValueId v, ValueId tlas_d0, ValueId tlas_d1, ValueId hit_inst, bool want_hi,
                       ValueId& out_blas_gload, ValueId pre_inst_lo = 0, ValueId pre_inst_hi = 0) {
    v = peel_lane_select_new(m, v);
    if (!v || v >= m.insts.size() || m.insts[v].op != (want_hi ? Op::Hi32 : Op::Lo32))
        return false;
    const ValueId sh = strip_cast(m, m.insts[v].args[0]);
    if (!sh || sh >= m.insts.size() || m.insts[sh].op != Op::IShl64)
        return false;
    uint32_t sh8 = 0;
    if (!get_const_u32(m, m.insts[sh].args[1], sh8) || sh8 != 8u)
        return false;
    const ValueId pk = strip_cast(m, m.insts[sh].args[0]);
    if (!pk || pk >= m.insts.size() || m.insts[pk].op != Op::Pack64)
        return false;
    if (!is_const_zero_peeled(m, m.insts[pk].args[1]))
        return false;
    const ValueId ex = peel_lane_select_new(m, m.insts[pk].args[0]);
    if (!ex || ex >= m.insts.size() || m.insts[ex].op != Op::Extract || m.insts[ex].sub != 0)
        return false;
    const ValueId gl = m.insts[ex].args[0];
    if (!gl || gl >= m.insts.size() || m.insts[gl].op != Op::GlobalLoad || m.insts[gl].sub != 1)
        return false;
    uint32_t off = 0;
    const ValueId gl_exec = m.insts[gl].extra.empty() ? 0 : m.insts[gl].extra[0];
    if (!match_inst_addr(m, m.insts[gl].args[0], m.insts[gl].args[1], tlas_d0, tlas_d1, hit_inst, off, gl_exec,
                         pre_inst_lo, pre_inst_hi) ||
        off != 0x3cu)
        return false;
    out_blas_gload = gl;
    return true;
}

// Match DXC's triangle primitive-index byte offset expression:
//   select(icmp.4(2, slot), ilshl_add(slot, 2, 0x34), 0x34)  where slot = iand(hit_tri, 7).
bool match_tri_prim_off(const IrModule& m, ValueId v, ValueId hit_tri, ValueId gload_exec = 0) {
    v = gload_exec ? peel_disjoint_phi(m, v, gload_exec) : peel_lane_select_new(m, v);
    if (!v || v >= m.insts.size() || m.insts[v].op != Op::Select)
        return false;
    uint32_t c34 = 0;
    if (!get_const_u32(m, m.insts[v].args[2], c34) || c34 != 0x34u)
        return false;
    const ValueId add =
        gload_exec ? peel_disjoint_phi(m, m.insts[v].args[1], gload_exec) : peel_lane_select_new(m, m.insts[v].args[1]);
    if (!add || add >= m.insts.size() || m.insts[add].op != Op::ILshlAdd)
        return false;
    uint32_t sh2 = 0, base34 = 0;
    if (!get_const_u32(m, m.insts[add].args[1], sh2) || sh2 != 2u || !get_const_u32(m, m.insts[add].args[2], base34) ||
        base34 != 0x34u)
        return false;
    const ValueId slot = gload_exec ? peel_disjoint_phi(m, m.insts[add].args[0], gload_exec)
                                    : peel_lane_select_new(m, m.insts[add].args[0]);
    if (!slot || slot >= m.insts.size() || m.insts[slot].op != Op::IAnd)
        return false;
    bool slot_ok = false;
    for (int s = 0; s < 2; ++s) {
        uint32_t c7 = 0;
        const ValueId src = gload_exec ? peel_disjoint_phi(m, m.insts[slot].args[1 - s], gload_exec)
                                       : peel_lane_select_new(m, m.insts[slot].args[1 - s]);
        if (get_const_u32(m, m.insts[slot].args[s], c7) && c7 == 7u && src == peel_lane_select_new(m, hit_tri))
            slot_ok = true;
    }
    if (!slot_ok)
        return false;
    const ValueId cmp = unwrap_exec_land(m, m.insts[v].args[0]);
    if (!cmp || cmp >= m.insts.size() || m.insts[cmp].op != Op::ICmp ||
        (m.insts[cmp].sub & 7u) != uint32_t(CmpPred::GT))
        return false;
    uint32_t c2 = 0;
    return get_const_u32(m, m.insts[cmp].args[0], c2) && c2 == 2u &&
           peel_lane_select_new(m, m.insts[cmp].args[1]) == slot;
}

// Match `tri_addr = blas_base + ((hit_tri >> 3) << 6)` from `(tri_lo, tri_hi)`.
bool match_tri_addr64(const IrModule& m, ValueId tri_lo, ValueId tri_hi, ValueId tlas_d0, ValueId tlas_d1,
                      ValueId hit_inst, ValueId hit_tri, ValueId pre_inst_lo = 0, ValueId pre_inst_hi = 0) {
    tri_lo = peel_lane_select_new(m, tri_lo);
    tri_hi = peel_lane_select_new(m, tri_hi);
    if (!tri_lo || !tri_hi || tri_lo >= m.insts.size() || tri_hi >= m.insts.size())
        return false;
    if (m.insts[tri_lo].op != Op::Extract || m.insts[tri_lo].sub != 0 || m.insts[tri_hi].op != Op::Extract ||
        m.insts[tri_hi].sub != 0)
        return false;
    const ValueId addc = m.insts[tri_lo].args[0];
    const ValueId coci = m.insts[tri_hi].args[0];
    if (!addc || addc >= m.insts.size() || m.insts[addc].op != Op::IAddCarry || !coci || coci >= m.insts.size() ||
        m.insts[coci].op != Op::IAddCoCi)
        return false;
    ValueId bgl0 = 0, bgl1 = 0;
    bool lo_ok = false, hi_ok = false;
    for (int s = 0; s < 2; ++s) {
        if (match_blas_base64(m, m.insts[addc].args[s], tlas_d0, tlas_d1, hit_inst, false, bgl0, pre_inst_lo,
                              pre_inst_hi) &&
            match_node_off64(m, m.insts[addc].args[1 - s], hit_tri, false))
            lo_ok = true;
        if (match_blas_base64(m, m.insts[coci].args[s], tlas_d0, tlas_d1, hit_inst, true, bgl1, pre_inst_lo,
                              pre_inst_hi) &&
            match_node_off64(m, m.insts[coci].args[1 - s], hit_tri, true))
            hi_ok = true;
    }
    return lo_ok && hi_ok && bgl0 && bgl0 == bgl1;
}

// Match `slot = iand(7, hit_tri)`.
bool match_tri_slot(const IrModule& m, ValueId v, ValueId hit_tri) {
    v = peel_lane_select_new(m, v);
    if (!v || v >= m.insts.size() || m.insts[v].op != Op::IAnd)
        return false;
    for (int s = 0; s < 2; ++s) {
        uint32_t c7 = 0;
        if (get_const_u32(m, m.insts[v].args[s], c7) && c7 == 7u &&
            peel_lane_select_new(m, m.insts[v].args[1 - s]) == peel_lane_select_new(m, hit_tri))
            return true;
    }
    return false;
}

// Match DXC's Xbox BVH4 triangle barycentric-rotation byte:
//   bary_byte = ilshr(extract.0(global_load.1(tri_addr | 0x3c)), iand(0x18, ishl(slot, 3)))
bool match_tri_bary_byte(const IrModule& m, ValueId v, ValueId tlas_d0, ValueId tlas_d1, ValueId hit_inst,
                         ValueId hit_tri) {
    v = peel_lane_select_new(m, v);
    if (!v || v >= m.insts.size() || m.insts[v].op != Op::ILShr)
        return false;
    const ValueId ex0 = peel_lane_select_new(m, m.insts[v].args[0]);
    const ValueId sh = peel_lane_select_new(m, m.insts[v].args[1]);
    if (!ex0 || ex0 >= m.insts.size() || m.insts[ex0].op != Op::Extract || m.insts[ex0].sub != 0)
        return false;
    const ValueId gl = m.insts[ex0].args[0];
    if (!gl || gl >= m.insts.size() || m.insts[gl].op != Op::GlobalLoad || m.insts[gl].sub != 1)
        return false;
    const ValueId gl_lo = peel_lane_select_new(m, m.insts[gl].args[0]);
    const ValueId gl_hi = peel_lane_select_new(m, m.insts[gl].args[1]);
    if (!gl_lo || gl_lo >= m.insts.size() || m.insts[gl_lo].op != Op::IOr)
        return false;
    ValueId base_lo = 0;
    for (int s = 0; s < 2; ++s) {
        uint32_t c3c = 0;
        if (get_const_u32(m, m.insts[gl_lo].args[s], c3c) && c3c == 0x3cu)
            base_lo = m.insts[gl_lo].args[1 - s];
    }
    if (!base_lo || !match_tri_addr64(m, base_lo, gl_hi, tlas_d0, tlas_d1, hit_inst, hit_tri))
        return false;
    if (!sh || sh >= m.insts.size() || m.insts[sh].op != Op::IAnd)
        return false;
    for (int s = 0; s < 2; ++s) {
        uint32_t c18 = 0;
        const ValueId inner = peel_lane_select_new(m, m.insts[sh].args[1 - s]);
        uint32_t c3 = 0;
        if (get_const_u32(m, m.insts[sh].args[s], c18) && c18 == 0x18u && inner && inner < m.insts.size() &&
            m.insts[inner].op == Op::IShl && get_const_u32(m, m.insts[inner].args[1], c3) && c3 == 3u &&
            match_tri_slot(m, m.insts[inner].args[0], hit_tri))
            return true;
    }
    return false;
}

// Match DXC's Xbox BVH4 triangle vertex-index map word (`ior3` combining 0x43312210 and 0x422 indexed by `slot`).
bool match_tri_vmap(const IrModule& m, ValueId v, ValueId hit_tri) {
    v = peel_lane_select_new(m, v);
    if (!v || v >= m.insts.size() || m.insts[v].op != Op::IOr3)
        return false;
    auto is_slot_shl2 = [&](ValueId x) -> bool {
        x = peel_lane_select_new(m, x);
        uint32_t c2 = 0;
        return x && x < m.insts.size() && m.insts[x].op == Op::IShl && get_const_u32(m, m.insts[x].args[1], c2) &&
               c2 == 2u && match_tri_slot(m, m.insts[x].args[0], hit_tri);
    };
    bool has_lo = false, has_mid = false, has_hi = false;
    for (int k = 0; k < 3; ++k) {
        const ValueId a = peel_lane_select_new(m, m.insts[v].args[k]);
        if (!a || a >= m.insts.size())
            return false;
        const IrInst& ai = m.insts[a];
        if (ai.op == Op::IBfeU) {
            uint32_t tbl = 0, w = 0;
            if (get_const_u32(m, ai.args[0], tbl) && tbl == 0x43312210u && is_slot_shl2(ai.args[1]) &&
                get_const_u32(m, ai.args[2], w) && w == 3u)
                has_lo = true;
        } else if (ai.op == Op::IAnd) {
            for (int s = 0; s < 2; ++s) {
                uint32_t mask = 0;
                if (!get_const_u32(m, ai.args[s], mask))
                    continue;
                const ValueId sh = peel_lane_select_new(m, ai.args[1 - s]);
                if (!sh || sh >= m.insts.size() || m.insts[sh].op != Op::IShl)
                    continue;
                uint32_t sha = 0;
                const ValueId sr = peel_lane_select_new(m, m.insts[sh].args[0]);
                if (!get_const_u32(m, m.insts[sh].args[1], sha) || !sr || sr >= m.insts.size() ||
                    m.insts[sr].op != Op::ILShr)
                    continue;
                uint32_t tbl = 0;
                if (mask == 0x70u && sha == 4u && get_const_u32(m, m.insts[sr].args[0], tbl) && tbl == 0x43312210u)
                    has_mid = true;
                else if (mask == 0x700u && sha == 8u && get_const_u32(m, m.insts[sr].args[0], tbl) && tbl == 0x422u &&
                         is_slot_shl2(m.insts[sr].args[1]))
                    has_hi = true;
            }
        }
    }
    return has_lo && has_mid && has_hi;
}

// Match `12 * ibfe_u(vmap, shift_src, 3)` and identify vertex index (0, 1, or 2) for VK_KHR_ray_tracing_position_fetch.
bool match_tri_vertex_off(const IrModule& m, ValueId v, ValueId tlas_d0, ValueId tlas_d1, ValueId hit_inst,
                          ValueId hit_tri, uint32_t& out_vert) {
    v = peel_lane_select_new(m, v);
    if (!v || v >= m.insts.size() ||
        (m.insts[v].op != Op::IMul24U && !(stage5_match_enabled() && m.insts[v].op == Op::IMul)))
        return false;
    ValueId bfe = 0;
    for (int s = 0; s < 2; ++s) {
        uint32_t c12 = 0;
        if (get_const_u32(m, m.insts[v].args[s], c12) && c12 == 12u)
            bfe = peel_lane_select_new(m, m.insts[v].args[1 - s]);
    }
    if (!bfe || bfe >= m.insts.size() || m.insts[bfe].op != Op::IBfeU)
        return false;
    uint32_t w3 = 0;
    if (!get_const_u32(m, m.insts[bfe].args[2], w3) || w3 != 3u)
        return false;
    if (!match_tri_vmap(m, m.insts[bfe].args[0], hit_tri))
        return false;
    const ValueId sh_and = peel_lane_select_new(m, m.insts[bfe].args[1]);
    if (!sh_and || sh_and >= m.insts.size() || m.insts[sh_and].op != Op::IAnd)
        return false;
    ValueId x = 0;
    for (int s = 0; s < 2; ++s) {
        uint32_t c12 = 0;
        if (get_const_u32(m, m.insts[sh_and].args[s], c12) && c12 == 12u)
            x = peel_lane_select_new(m, m.insts[sh_and].args[1 - s]);
    }
    if (!x || x >= m.insts.size())
        return false;
    // v2: shift_src = iand(12, bary_byte)
    if (match_tri_bary_byte(m, x, tlas_d0, tlas_d1, hit_inst, hit_tri)) {
        out_vert = 2u;
        return true;
    }
    // v1: shift_src = iand(12, ishl(bary_byte, 2))
    if (m.insts[x].op == Op::IShl) {
        uint32_t c2 = 0;
        if (get_const_u32(m, m.insts[x].args[1], c2) && c2 == 2u) {
            const ValueId src = peel_lane_select_new(m, m.insts[x].args[0]);
            if (match_tri_bary_byte(m, src, tlas_d0, tlas_d1, hit_inst, hit_tri)) {
                out_vert = 1u;
                return true;
            }
            // v0: shift_src = iand(12, ishl(ilshr(0x10218, iand(30, ishl(bary_byte, 1))), 2))
            if (src && src < m.insts.size() && m.insts[src].op == Op::ILShr) {
                uint32_t c_lut = 0;
                const ValueId idx = peel_lane_select_new(m, m.insts[src].args[1]);
                if (get_const_u32(m, m.insts[src].args[0], c_lut) && c_lut == 0x10218u && idx && idx < m.insts.size() &&
                    m.insts[idx].op == Op::IAnd) {
                    for (int s = 0; s < 2; ++s) {
                        uint32_t c30 = 0;
                        const ValueId sh1 = peel_lane_select_new(m, m.insts[idx].args[1 - s]);
                        uint32_t c1 = 0;
                        if (get_const_u32(m, m.insts[idx].args[s], c30) && c30 == 30u && sh1 && sh1 < m.insts.size() &&
                            m.insts[sh1].op == Op::IShl && get_const_u32(m, m.insts[sh1].args[1], c1) && c1 == 1u &&
                            match_tri_bary_byte(m, m.insts[sh1].args[0], tlas_d0, tlas_d1, hit_inst, hit_tri)) {
                            out_vert = 0u;
                            return true;
                        }
                    }
                }
            }
        }
    }
    return false;
}

// Match all Xbox BVH4 metadata GlobalLoad instructions in `blocks_to_scan` derived from
// `(tlas_d0, tlas_d1, hit_inst, hit_tri)` (or precomputed `(pre_inst_lo, pre_inst_hi, hit_tri)`).
void match_bvh4_metadata_loads(const IrModule& m, const std::vector<std::vector<ValueId>>& users,
                               const std::vector<BlockId>& blocks_to_scan, ValueId tlas_d0, ValueId tlas_d1,
                               ValueId hit_inst, ValueId hit_tri, std::vector<Bvh4MetaReplacement>& out,
                               const std::unordered_set<ValueId>* ignore_users,
                               const std::unordered_set<BlockId>* ignore_blocks,
                               const std::vector<BlockId>* def_blk_ptr, bool allow_o2w, bool allow_pos,
                               ValueId pre_inst_lo, ValueId pre_inst_hi) {
    if (!hit_inst && !(pre_inst_lo && pre_inst_hi))
        return;

    // For large block lists (e.g. `outside_blocks`), collect only candidate GlobalLoads reachable forward through
    // address-forming ops from `hit_inst` / `pre_inst_lo` / `pre_inst_hi` (plus their backward-peeled roots) and
    // visit them in exact `(blocks_to_scan, body)` order.
    thread_local std::vector<uint32_t> blk_epoch;
    thread_local std::vector<uint32_t> blk_rank;
    thread_local uint32_t cur_blk_ep = 0;
    thread_local std::vector<uint32_t> val_epoch;
    thread_local uint32_t cur_val_ep = 0;
    thread_local std::vector<uint32_t> cand_epoch;
    thread_local std::vector<uint32_t> cand_blk_epoch;
    thread_local uint32_t cur_cand_ep = 0;
    thread_local std::vector<ValueId> fwd_work;
    thread_local std::vector<BlockId> cand_blocks;

    bool filter_cands = false;
    const std::vector<BlockId>* scan_blocks = &blocks_to_scan;
    if (blocks_to_scan.size() > 8 && !users.empty()) {
        filter_cands = true;
        const size_t nb = m.blocks.size();
        const size_t ni = m.insts.size();
        if (blk_epoch.size() < nb) {
            blk_epoch.resize(nb, 0);
            blk_rank.resize(nb, 0);
            cand_blk_epoch.resize(nb, 0);
        }
        if (val_epoch.size() < ni) {
            val_epoch.resize(ni, 0);
            cand_epoch.resize(ni, 0);
        }
        if (++cur_blk_ep == 0) {
            std::fill(blk_epoch.begin(), blk_epoch.end(), 0);
            cur_blk_ep = 1;
        }
        if (++cur_val_ep == 0) {
            std::fill(val_epoch.begin(), val_epoch.end(), 0);
            cur_val_ep = 1;
        }
        if (++cur_cand_ep == 0) {
            std::fill(cand_epoch.begin(), cand_epoch.end(), 0);
            std::fill(cand_blk_epoch.begin(), cand_blk_epoch.end(), 0);
            cur_cand_ep = 1;
        }
        for (uint32_t ri = 0; ri < uint32_t(blocks_to_scan.size()); ++ri) {
            const BlockId b = blocks_to_scan[ri];
            if (b < nb && !m.blocks[b].dead && blk_epoch[b] != cur_blk_ep) {
                blk_epoch[b] = cur_blk_ep;
                blk_rank[b] = ri;
            }
        }
        fwd_work.clear();
        cand_blocks.clear();
        auto seed_backward = [&](auto&& self, ValueId v, int depth) -> void {
            if (!v || v >= ni || depth > 24)
                return;
            if (val_epoch[v] == cur_val_ep)
                return;
            val_epoch[v] = cur_val_ep;
            fwd_work.push_back(v);
            const IrInst& vi = m.insts[v];
            if (vi.op == Op::Copy || vi.op == Op::Bitcast || vi.op == Op::ReadFirstLane) {
                self(self, vi.args[0], depth + 1);
            } else if (vi.op == Op::LaneSelect) {
                self(self, vi.args[1], depth + 1);
                self(self, vi.args[2], depth + 1);
            } else if (vi.op == Op::Phi && vi.extra.size() == 4) {
                self(self, vi.extra[0], depth + 1);
                self(self, vi.extra[2], depth + 1);
            }
        };
        if (hit_inst)
            seed_backward(seed_backward, hit_inst, 0);
        if (pre_inst_lo)
            seed_backward(seed_backward, pre_inst_lo, 0);
        if (pre_inst_hi)
            seed_backward(seed_backward, pre_inst_hi, 0);

        while (!fwd_work.empty()) {
            const ValueId cur = fwd_work.back();
            fwd_work.pop_back();
            if (cur >= users.size())
                continue;
            for (ValueId u : users[cur]) {
                if (u >= ni || (m.insts[u].flags & IF_Dead))
                    continue;
                const IrInst& ui = m.insts[u];
                if (ui.op == Op::GlobalLoad) {
                    if (ui.sub == 1 || (ui.sub == 4 && allow_o2w) || (ui.sub == 3 && allow_pos && hit_tri)) {
                        if (ui.block < nb && blk_epoch[ui.block] == cur_blk_ep && cand_epoch[u] != cur_cand_ep) {
                            cand_epoch[u] = cur_cand_ep;
                            if (cand_blk_epoch[ui.block] != cur_cand_ep) {
                                cand_blk_epoch[ui.block] = cur_cand_ep;
                                cand_blocks.push_back(ui.block);
                            }
                        }
                    }
                    if (ui.sub == 1 && val_epoch[u] != cur_val_ep) {
                        val_epoch[u] = cur_val_ep;
                        fwd_work.push_back(u);
                    }
                    continue;
                }
                bool propagate = false;
                switch (ui.op) {
                case Op::Copy:
                case Op::Bitcast:
                case Op::ReadFirstLane:
                case Op::Phi:
                case Op::ILShr:
                case Op::Pack64:
                case Op::IShl64:
                case Op::Lo32:
                case Op::Hi32:
                case Op::IAddCarry:
                case Op::IAddCoCi:
                case Op::IOr:
                    propagate = true;
                    break;
                case Op::Extract:
                    propagate = (ui.sub == 0);
                    break;
                case Op::LaneSelect:
                    propagate = (ui.args[1] == cur || ui.args[2] == cur);
                    break;
                default:
                    break;
                }
                if (propagate && val_epoch[u] != cur_val_ep) {
                    val_epoch[u] = cur_val_ep;
                    fwd_work.push_back(u);
                }
            }
        }
        if (cand_blocks.empty())
            return;
        if (cand_blocks.size() > 1) {
            std::sort(cand_blocks.begin(), cand_blocks.end(),
                      [&](BlockId a, BlockId b) { return blk_rank[a] < blk_rank[b]; });
        }
        scan_blocks = &cand_blocks;
    }

    std::vector<Bvh4MetaReplacement> pending_blas_hdr_3c;
    uint32_t matched_vert_mask = 0;
    for (BlockId b : *scan_blocks) {
        if (b >= m.blocks.size() || m.blocks[b].dead)
            continue;
        for (ValueId id : m.blocks[b].body) {
            if (filter_cands && (id >= cand_epoch.size() || cand_epoch[id] != cur_cand_ep))
                continue;
            const IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || ins.op != Op::GlobalLoad)
                continue;

            // 0a. Instance ObjectToWorld 3x4 rows: GlobalLoad.4 at inst_addr + {0x00, 0x10, 0x20} -> channels 10..21.
            if (ins.sub == 4 && allow_o2w) {
                uint32_t inst_off = 0;
                const ValueId gl_exec = ins.extra.empty() ? 0 : ins.extra[0];
                if (match_inst_addr(m, ins.args[0], ins.args[1], tlas_d0, tlas_d1, hit_inst, inst_off, gl_exec,
                                    pre_inst_lo, pre_inst_hi) &&
                    (inst_off == 0x00u || inst_off == 0x10u || inst_off == 0x20u)) {
                    const uint32_t row = inst_off >> 4;
                    for (ValueId u : users[id]) {
                        if (u < m.insts.size() && !(m.insts[u].flags & IF_Dead) && m.insts[u].op == Op::Extract &&
                            m.insts[u].sub < 4u) {
                            out.push_back({u, 10u + row * 4u + m.insts[u].sub, id});
                        }
                    }
                }
                continue;
            }

            // 0b. Triangle vertex position fetch: GlobalLoad.3 at tri_addr + 12 * v_idx -> channels 22..30.
            if (ins.sub == 3 && allow_pos && hit_tri) {
                const ValueId lo = peel_lane_select_new(m, ins.args[0]);
                const ValueId hi = peel_lane_select_new(m, ins.args[1]);
                if (lo && hi && lo < m.insts.size() && hi < m.insts.size() && m.insts[lo].op == Op::Extract &&
                    m.insts[lo].sub == 0 && m.insts[hi].op == Op::Extract && m.insts[hi].sub == 0) {
                    const ValueId addc = m.insts[lo].args[0];
                    const ValueId coci = m.insts[hi].args[0];
                    if (addc && addc < m.insts.size() && m.insts[addc].op == Op::IAddCarry && coci &&
                        coci < m.insts.size() && m.insts[coci].op == Op::IAddCoCi) {
                        uint32_t vert_idx = 0;
                        ValueId tri_lo = 0, tri_hi = 0;
                        bool off_ok = false, hi_zero_ok = false;
                        for (int s = 0; s < 2; ++s) {
                            if (match_tri_vertex_off(m, m.insts[addc].args[s], tlas_d0, tlas_d1, hit_inst, hit_tri,
                                                     vert_idx)) {
                                tri_lo = m.insts[addc].args[1 - s];
                                off_ok = true;
                            }
                            if (is_const_zero_peeled(m, m.insts[coci].args[s])) {
                                tri_hi = m.insts[coci].args[1 - s];
                                hi_zero_ok = true;
                            }
                        }
                        if (off_ok && hi_zero_ok &&
                            match_tri_addr64(m, tri_lo, tri_hi, tlas_d0, tlas_d1, hit_inst, hit_tri, pre_inst_lo,
                                             pre_inst_hi)) {
                            matched_vert_mask |= (1u << vert_idx);
                            for (ValueId u : users[id]) {
                                if (u < m.insts.size() && !(m.insts[u].flags & IF_Dead) &&
                                    m.insts[u].op == Op::Extract && m.insts[u].sub < 3u) {
                                    out.push_back({u, 22u + vert_idx * 3u + m.insts[u].sub, id});
                                }
                            }
                        }
                    }
                }
                continue;
            }

            if (ins.sub != 1)
                continue;
            // Find the single Extract.0 of this GlobalLoad.1.
            ValueId ex0 = 0;
            for (ValueId u : users[id]) {
                if (u < m.insts.size() && !(m.insts[u].flags & IF_Dead) && m.insts[u].op == Op::Extract &&
                    m.insts[u].sub == 0) {
                    ex0 = u;
                    break;
                }
            }
            if (!ex0)
                continue;

            // 1. Direct TLAS instance node loads: +0x30 (CustomIndex), +0x34 (SbtOffset), +0x70 (InstanceId).
            uint32_t inst_off = 0;
            const ValueId gl_exec = ins.extra.empty() ? 0 : ins.extra[0];
            if (match_inst_addr(m, ins.args[0], ins.args[1], tlas_d0, tlas_d1, hit_inst, inst_off, gl_exec, pre_inst_lo,
                                pre_inst_hi)) {
                if (inst_off == 0x70u) {
                    out.push_back({ex0, 7u, id});
                    continue;
                }
                if (inst_off == 0x30u || inst_off == 0x34u) {
                    // Only safe if every non-Copy/Bitcast/LaneSelect/Phi use masks to low <=24 bits (so top byte
                    // InstanceMask / InstanceFlags is never observed).
                    const ValueId gload_exec = ins.extra.empty() ? 0 : ins.extra[0];
                    const std::unordered_set<ValueId> empty_dead;
                    bool all_low24 = true;
                    std::vector<ValueId> work{ex0};
                    std::unordered_set<ValueId> vis;
                    while (!work.empty() && all_low24) {
                        const ValueId cur = work.back();
                        work.pop_back();
                        if (!vis.insert(cur).second)
                            continue;
                        for (ValueId u : users[cur]) {
                            if (u >= m.insts.size() || (m.insts[u].flags & IF_Dead))
                                continue;
                            if (ignore_users && ignore_users->count(u))
                                continue;
                            if (ignore_blocks && def_blk_ptr && (*def_blk_ptr)[u] != UINT32_MAX &&
                                ignore_blocks->count((*def_blk_ptr)[u]))
                                continue;
                            const IrInst& ui = m.insts[u];
                            if (ui.op == Op::Copy || ui.op == Op::Bitcast || ui.op == Op::IAdd || ui.op == Op::ISub) {
                                // Copy/Bitcast preserve bits; IAdd/ISub carries only propagate upward from low bits
                                // to high bits, so masking out bits [31:24] downstream proves top byte is unobserved.
                                work.push_back(u);
                                continue;
                            }
                            if (ui.op == Op::Phi) {
                                if (only_dead_vgpr_carryover(m, users, u, gload_exec, empty_dead, ignore_blocks,
                                                             def_blk_ptr, ignore_users))
                                    continue;
                                work.push_back(u);
                                continue;
                            }
                            if (ui.op == Op::LaneSelect && ui.args[0] != cur) {
                                if (ui.args[2] == cur && ui.args[1] != cur &&
                                    ((gload_exec && b1_implies(m, gload_exec, ui.args[0])) ||
                                     inactive_lanes_unobserved(m, users, u, ui.args[0], empty_dead, ignore_blocks,
                                                               def_blk_ptr, ignore_users) ||
                                     only_dead_vgpr_carryover(m, users, u, gload_exec, empty_dead, ignore_blocks,
                                                              def_blk_ptr, ignore_users, ui.args[0])))
                                    continue;
                                work.push_back(u);
                                continue;
                            }
                            if (ui.op == Op::IAnd) {
                                const ValueId other = (ui.args[0] == cur) ? ui.args[1] : ui.args[0];
                                uint32_t cm = 0xffffffffu;
                                if (get_const_u32(m, other, cm) && (cm & 0xff000000u) == 0u)
                                    continue;
                            }
                            if (ui.op == Op::IBfeU && ui.args[0] == cur) {
                                uint32_t off = 99, wid = 99;
                                if (get_const_u32(m, ui.args[1], off) && get_const_u32(m, ui.args[2], wid) &&
                                    off + wid <= 24u)
                                    continue;
                            }
                            if (ui.op == Op::ILShr && ui.args[0] == cur) {
                                uint32_t sh = 99;
                                if (get_const_u32(m, ui.args[1], sh) && sh < 24u) {
                                    bool all_in24 = true;
                                    for (ValueId su : users[u]) {
                                        if (su >= m.insts.size() || (m.insts[su].flags & IF_Dead))
                                            continue;
                                        if (ignore_users && ignore_users->count(su))
                                            continue;
                                        if (ignore_blocks && def_blk_ptr && (*def_blk_ptr)[su] != UINT32_MAX &&
                                            ignore_blocks->count((*def_blk_ptr)[su]))
                                            continue;
                                        const IrInst& sui = m.insts[su];
                                        if (sui.op == Op::IAnd) {
                                            const ValueId so = (sui.args[0] == u) ? sui.args[1] : sui.args[0];
                                            uint32_t scm = 0xffffffffu;
                                            if (get_const_u32(m, so, scm) &&
                                                ((uint64_t(scm) << sh) & ~0xffffffull) == 0ull)
                                                continue;
                                        }
                                        all_in24 = false;
                                        break;
                                    }
                                    if (all_in24)
                                        continue;
                                }
                            }
                            all_low24 = false;
                            break;
                        }
                    }
                    if (all_low24)
                        out.push_back({ex0, inst_off == 0x30u ? 5u : 6u, id});
                }
                continue;
            }

            // 2. BLAS header +0x3c (leaf compression scale/rotation word) -> constant 0u when position fetch matched.
            if (!hit_tri)
                continue;
            const ValueId lo = peel_lane_select_new(m, ins.args[0]);
            const ValueId hi = peel_lane_select_new(m, ins.args[1]);
            if (!lo || !hi || lo >= m.insts.size() || hi >= m.insts.size())
                continue;

            if (allow_pos && m.insts[lo].op == Op::IOr) {
                ValueId base_lo = 0;
                for (int s = 0; s < 2; ++s) {
                    uint32_t c3c = 0;
                    if (get_const_u32(m, m.insts[lo].args[s], c3c) && c3c == 0x3cu)
                        base_lo = m.insts[lo].args[1 - s];
                }
                ValueId bgl0 = 0, bgl1 = 0;
                if (base_lo &&
                    match_blas_base64(m, base_lo, tlas_d0, tlas_d1, hit_inst, false, bgl0, pre_inst_lo, pre_inst_hi) &&
                    match_blas_base64(m, hi, tlas_d0, tlas_d1, hit_inst, true, bgl1, pre_inst_lo, pre_inst_hi) &&
                    bgl0 == bgl1) {
                    pending_blas_hdr_3c.push_back({ex0, kMetaConstZero, id});
                    continue;
                }
            }

            // 2a. GeometryIndex: lo = ior(extract(iadd_carry(blas_lo, tri_off_lo), 0), 0x30)
            if (m.insts[lo].op == Op::IOr) {
                ValueId base_lo = 0;
                for (int s = 0; s < 2; ++s) {
                    uint32_t c30 = 0;
                    if (get_const_u32(m, m.insts[lo].args[s], c30) && c30 == 0x30u)
                        base_lo = peel_lane_select_new(m, m.insts[lo].args[1 - s]);
                }
                if (base_lo && base_lo < m.insts.size() && m.insts[base_lo].op == Op::Extract &&
                    m.insts[base_lo].sub == 0 && m.insts[hi].op == Op::Extract && m.insts[hi].sub == 0) {
                    const ValueId addc = m.insts[base_lo].args[0];
                    const ValueId coci = m.insts[hi].args[0];
                    if (addc && addc < m.insts.size() && m.insts[addc].op == Op::IAddCarry && coci &&
                        coci < m.insts.size() && m.insts[coci].op == Op::IAddCoCi) {
                        ValueId bgl0 = 0, bgl1 = 0;
                        bool lo_ok = false, hi_ok = false;
                        for (int s = 0; s < 2; ++s) {
                            if (match_blas_base64(m, m.insts[addc].args[s], tlas_d0, tlas_d1, hit_inst, false, bgl0,
                                                  pre_inst_lo, pre_inst_hi) &&
                                match_node_off64(m, m.insts[addc].args[1 - s], hit_tri, false, gl_exec))
                                lo_ok = true;
                            if (match_blas_base64(m, m.insts[coci].args[s], tlas_d0, tlas_d1, hit_inst, true, bgl1,
                                                  pre_inst_lo, pre_inst_hi) &&
                                match_node_off64(m, m.insts[coci].args[1 - s], hit_tri, true, gl_exec))
                                hi_ok = true;
                        }
                        if (lo_ok && hi_ok && bgl0 == bgl1) {
                            // Verify every live user of ex0 (through Copy/Bitcast/LaneSelect(args[1])/dead-carryover)
                            // is `ilshr(..., 8)`.
                            const ValueId gload_exec = ins.extra.empty() ? 0 : ins.extra[0];
                            const std::unordered_set<ValueId> empty_dead;
                            std::vector<ValueId> shr8s;
                            bool all_shr8 = true;
                            std::vector<ValueId> gw{ex0};
                            std::unordered_set<ValueId> gvis;
                            while (!gw.empty() && all_shr8) {
                                const ValueId cur = gw.back();
                                gw.pop_back();
                                if (!gvis.insert(cur).second)
                                    continue;
                                for (ValueId u : users[cur]) {
                                    if (u >= m.insts.size() || (m.insts[u].flags & IF_Dead))
                                        continue;
                                    if (ignore_users && ignore_users->count(u))
                                        continue;
                                    if (ignore_blocks && def_blk_ptr && (*def_blk_ptr)[u] != UINT32_MAX &&
                                        ignore_blocks->count((*def_blk_ptr)[u]))
                                        continue;
                                    const IrInst& ui = m.insts[u];
                                    if (ui.op == Op::Copy || ui.op == Op::Bitcast) {
                                        gw.push_back(u);
                                        continue;
                                    }
                                    if (ui.op == Op::Phi) {
                                        if (only_dead_vgpr_carryover(m, users, u, gload_exec, empty_dead, ignore_blocks,
                                                                     def_blk_ptr, ignore_users))
                                            continue;
                                        all_shr8 = false;
                                        break;
                                    }
                                    if (ui.op == Op::LaneSelect && ui.args[0] != cur) {
                                        if (ui.args[2] == cur && ui.args[1] != cur &&
                                            ((gload_exec && b1_implies(m, gload_exec, ui.args[0])) ||
                                             only_dead_vgpr_carryover(m, users, u, gload_exec, empty_dead,
                                                                      ignore_blocks, def_blk_ptr, ignore_users,
                                                                      ui.args[0])))
                                            continue;
                                        if (ui.args[1] == cur) {
                                            gw.push_back(u);
                                            continue;
                                        }
                                        all_shr8 = false;
                                        break;
                                    }
                                    uint32_t c8 = 0;
                                    if (ui.op == Op::ILShr && ui.args[0] == cur && get_const_u32(m, ui.args[1], c8) &&
                                        c8 == 8u) {
                                        shr8s.push_back(u);
                                    } else {
                                        all_shr8 = false;
                                        break;
                                    }
                                }
                            }
                            if (all_shr8 && !shr8s.empty()) {
                                for (ValueId s8 : shr8s)
                                    out.push_back({s8, 8u, id});
                                continue;
                            }
                        }
                    }
                }
            }

            // 2b. PrimitiveIndex: lo = extract(iadd_carry(tri_plus_prim_lo, blas_lo), 0)
            if (m.insts[lo].op == Op::Extract && m.insts[lo].sub == 0 && m.insts[hi].op == Op::Extract &&
                m.insts[hi].sub == 0) {
                const ValueId addc2 = m.insts[lo].args[0];
                const ValueId coci2 = m.insts[hi].args[0];
                if (addc2 && addc2 < m.insts.size() && m.insts[addc2].op == Op::IAddCarry && coci2 &&
                    coci2 < m.insts.size() && m.insts[coci2].op == Op::IAddCoCi) {
                    ValueId bgl0 = 0, bgl1 = 0;
                    ValueId tp_lo = 0, tp_hi = 0;
                    for (int s = 0; s < 2; ++s) {
                        if (match_blas_base64(m, m.insts[addc2].args[s], tlas_d0, tlas_d1, hit_inst, false, bgl0,
                                              pre_inst_lo, pre_inst_hi))
                            tp_lo = peel_lane_select_new(m, m.insts[addc2].args[1 - s]);
                        if (match_blas_base64(m, m.insts[coci2].args[s], tlas_d0, tlas_d1, hit_inst, true, bgl1,
                                              pre_inst_lo, pre_inst_hi))
                            tp_hi = peel_lane_select_new(m, m.insts[coci2].args[1 - s]);
                    }
                    if (bgl0 && bgl0 == bgl1 && tp_lo && tp_hi && m.insts[tp_lo].op == Op::Extract &&
                        m.insts[tp_lo].sub == 0 && m.insts[tp_hi].op == Op::Extract && m.insts[tp_hi].sub == 0) {
                        const ValueId addc1 = m.insts[tp_lo].args[0];
                        const ValueId coci1 = m.insts[tp_hi].args[0];
                        if (addc1 && addc1 < m.insts.size() && m.insts[addc1].op == Op::IAddCarry && coci1 &&
                            coci1 < m.insts.size() && m.insts[coci1].op == Op::IAddCoCi) {
                            bool p_lo_ok = false, p_hi_ok = false;
                            for (int s = 0; s < 2; ++s) {
                                if (match_tri_prim_off(m, m.insts[addc1].args[s], hit_tri, gl_exec) &&
                                    match_node_off64(m, m.insts[addc1].args[1 - s], hit_tri, false, gl_exec))
                                    p_lo_ok = true;
                                if (is_const_zero_peeled(m, m.insts[coci1].args[s]) &&
                                    match_node_off64(m, m.insts[coci1].args[1 - s], hit_tri, true, gl_exec))
                                    p_hi_ok = true;
                            }
                            if (p_lo_ok && p_hi_ok)
                                out.push_back({ex0, 9u, id});
                        }
                    }
                }
            }
        }
    }
    if (matched_vert_mask == 0x7u) {
        for (const auto& r : pending_blas_hdr_3c)
            out.push_back(r);
    }
}

// Check if every live user of `root` (a `LaneSelect(ls_exec, new_v, old_v)`) outside `dead` is ONLY a dead VGPR
// carryover through Phi/Copy/Bitcast into `args[2]` of a LaneSelect where EITHER:
//   - `b1_implies(m, ls_exec, ui.args[0])` (every lane written by `root` is unconditionally overwritten by `ui`), OR
//   - an Undef Phi arm was crossed along the chain (dead physical VGPR reuse).
// Check if `val` (produced by `LaneSelect(ls_exec, new_v, old_v)`) has NO live consumer that can ever observe
// its inactive lanes `!ls_exec`: every live consumer either executes strictly under a predicate implying `ls_exec`
// (so `!ls_exec` lanes are masked off) or flows solely into dead carryovers / ignored blocks / ignored users.
// Check if Ty::Mask `mask_val` is structurally identical to `MaskFromLane(b1_val)` (matching MaskFromLane, MaskAnd,

std::unordered_set<ValueId>
compute_meta_dead_set(const IrModule& m, const std::vector<std::vector<ValueId>>& users,
                      const std::vector<Bvh4MetaReplacement>& metas, const std::unordered_set<BlockId>& skip_blocks,
                      const std::vector<BlockId>& def_blk, std::vector<std::pair<ValueId, ValueId>>& ls_bypass,
                      bool ignore_users_in_skip, const std::unordered_set<ValueId>* ignore_users) {
    std::unordered_set<ValueId> dead;
    std::vector<ValueId> work;
    for (const auto& mr : metas) {
        if (dead.insert(mr.old_val).second)
            work.push_back(mr.old_val);
    }
    auto enqueue_operands = [&](ValueId id) {
        const IrInst& ins = m.insts[id];
        for (ValueId a : ins.args)
            if (a && !dead.count(a))
                work.push_back(a);
        for (ValueId a : ins.extra)
            if (a && !dead.count(a))
                work.push_back(a);
    };
    std::vector<ValueId> roots = work;
    work.clear();
    for (ValueId r : roots)
        enqueue_operands(r);

    std::vector<ValueId> deferred_ls;
    std::unordered_set<ValueId> bypass_targets;
    for (int fp = 0; fp < 6; ++fp) {
        const size_t dead_before = dead.size();
        while (!work.empty()) {
            const ValueId cur = work.back();
            work.pop_back();
            if (!cur || cur >= m.insts.size() || dead.count(cur))
                continue;
            if (def_blk[cur] == UINT32_MAX || skip_blocks.count(def_blk[cur]))
                continue;
            const IrInst& ins = m.insts[cur];
            if (ins.flags & IF_Dead)
                continue;
            if (ins.op != Op::GlobalLoad && ins.op != Op::Extract && ins.op != Op::Copy && ins.op != Op::Bitcast &&
                ins.op != Op::LaneSelect && ins.op != Op::Select && ins.op != Op::Phi && ins.op != Op::IOr &&
                ins.op != Op::IOr3 && ins.op != Op::IAnd && ins.op != Op::ILShr && ins.op != Op::IShl &&
                ins.op != Op::ILshlAdd && ins.op != Op::IAdd && ins.op != Op::IBfeU && ins.op != Op::IMul24U &&
                !(stage5_match_enabled() && ins.op == Op::IMul) && ins.op != Op::Pack64 && ins.op != Op::IShl64 &&
                ins.op != Op::Lo32 && ins.op != Op::Hi32 && ins.op != Op::IAddCarry && ins.op != Op::IAddCoCi &&
                ins.op != Op::ICmp && ins.op != Op::LAnd)
                continue;
            bool all_users_dead = !bypass_targets.count(cur);
            if (all_users_dead) {
                for (ValueId u : users[cur]) {
                    if (u >= m.insts.size() || (m.insts[u].flags & IF_Dead))
                        continue;
                    if (ignore_users && ignore_users->count(u))
                        continue;
                    if (ignore_users_in_skip && def_blk[u] != UINT32_MAX && skip_blocks.count(def_blk[u]))
                        continue;
                    if (!dead.count(u)) {
                        all_users_dead = false;
                        break;
                    }
                }
            }
            bool via_bypass = false;
            ValueId bypass_tgt = 0;
            if (!all_users_dead && ins.op == Op::LaneSelect && ins.args[2] &&
                only_dead_vgpr_carryover(m, users, cur, ins.args[0], dead,
                                         ignore_users_in_skip ? &skip_blocks : nullptr, &def_blk, ignore_users)) {
                // Peel chained LaneSelects in `args[2]` whose predicate implies `ins.args[0]`:
                // on every `!ins.args[0]` lane (the only lanes of `cur` ever observed), `!e2` also holds so
                // `LaneSelect(e2, _, prev) == prev` identically. This unpins dead metadata-address LaneSelects
                // when a load reuses its own address VGPR.
                bypass_tgt = ins.args[2];
                for (int d = 0; d < 16 && bypass_tgt && bypass_tgt < m.insts.size(); ++d) {
                    const IrInst& bi = m.insts[bypass_tgt];
                    if (bi.op == Op::LaneSelect && bi.args[2] && b1_implies(m, bi.args[0], ins.args[0])) {
                        bypass_tgt = bi.args[2];
                        continue;
                    }
                    break;
                }
                ls_bypass.push_back({cur, bypass_tgt});
                bypass_targets.insert(bypass_tgt);
                all_users_dead = true;
                via_bypass = true;
            }
            if (all_users_dead) {
                dead.insert(cur);
                if (via_bypass) {
                    // Only args[0] (exec), args[1] (dead metadata value), and any peeled intermediate
                    // LaneSelects lost a user; `bypass_tgt` is the live bypass replacement.
                    if (ins.args[0] && !dead.count(ins.args[0]))
                        work.push_back(ins.args[0]);
                    if (ins.args[1] && !dead.count(ins.args[1]))
                        work.push_back(ins.args[1]);
                    if (ins.args[2] && ins.args[2] != bypass_tgt && !dead.count(ins.args[2]))
                        work.push_back(ins.args[2]);
                } else {
                    enqueue_operands(cur);
                }
            } else if (ins.op == Op::LaneSelect) {
                deferred_ls.push_back(cur);
            } else if (ins.op == Op::Phi) {
                // Propagate backward through live carryover Phis so upstream LaneSelects (e.g. inst_addr_lo/hi)
                // get added to `deferred_ls` and re-checked once sibling metadata loads die.
                for (size_t k = 0; k + 1 < ins.extra.size(); k += 2) {
                    const ValueId a = ins.extra[k];
                    if (a && a < m.insts.size() && m.insts[a].op == Op::LaneSelect && !dead.count(a))
                        deferred_ls.push_back(a);
                }
            }
        }
        if (dead.size() == dead_before || deferred_ls.empty())
            break;
        work.swap(deferred_ls);
        deferred_ls.clear();
    }
    return dead;
}

} // namespace xlat::ir::rq_detail
