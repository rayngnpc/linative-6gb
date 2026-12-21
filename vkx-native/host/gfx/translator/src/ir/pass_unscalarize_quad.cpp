// Wave reduction matching and pixel quad-uniform reduction elimination for pass_unscalarize.
#include "pass_unscalarize_internal.h"

namespace xlat::ir::unscalar_detail {

bool Unscalarizer::match_reduction(ValueId root_id, WaveReduction& out) const {
    const IrInst& root = m.insts[root_id];
    if (root.flags & IF_Dead)
        return false;
    uint32_t rl_lane = 0;
    ValueId start_vec = 0;
    if (root.op == Op::ReadLane) {
        if (!m.is_const32(root.args[1], rl_lane) || (rl_lane & uint32_t(m.wave - 1)) != 0)
            return false;
        start_vec = root.args[0];
    } else if (root.op == Op::ReadFirstLane) {
        bool all1 = false;
        if (!m.is_const_mask(root.args[1], all1) || !all1)
            return false;
        start_vec = root.args[0];
    } else {
        return false;
    }

    start_vec = strip_copy_bitcast(m, start_vec);
    if (!start_vec)
        return false;
    const IrInst& sv = m.insts[start_vec];
    uint32_t ident = 0;
    if (!is_idempotent_int_red_op(sv.op, ident) || sv.ty != Ty::U32)
        return false;

    const Op red_op = sv.op;
    const BlockId blk = root.block;
    if (sv.block != blk)
        return false;

    // Walk backward from start_vec within the same block across red_op, lane moves, LaneSelect(dpp16.ok, ...),
    // Copy, Bitcast, and ReadLane(..., 32) to discover the unique leaf value `masked_val`.
    std::unordered_set<ValueId> visited;
    std::unordered_set<ValueId> leaves;
    std::vector<ValueId> stk{start_vec};
    while (!stk.empty()) {
        ValueId cur = stk.back();
        stk.pop_back();
        if (!cur || !visited.insert(cur).second)
            continue;
        const IrInst& d = m.insts[cur];
        if (d.block != blk) {
            leaves.insert(cur);
            visited.erase(cur);
            continue;
        }
        if (d.op == Op::Copy || d.op == Op::Bitcast) {
            stk.push_back(d.args[0]);
        } else if (d.op == red_op && d.ty == Ty::U32) {
            stk.push_back(d.args[0]);
            stk.push_back(d.args[1]);
        } else if (d.op == Op::Dpp8) {
            bool all1 = false;
            if (!m.is_const_mask(d.args[1], all1) || !all1)
                return false;
            stk.push_back(d.args[0]);
        } else if (d.op == Op::Extract && d.sub == 0 && d.args[0] && m.insts[d.args[0]].op == Op::Dpp16) {
            const IrInst& d16 = m.insts[d.args[0]];
            bool all1 = false;
            if (!m.is_const_mask(d16.args[1], all1) || !all1)
                return false;
            visited.insert(d.args[0]);
            stk.push_back(d16.args[0]);
        } else if (d.op == Op::LaneSelect) {
            // Check DPP16 write_ok pattern: lane_select(extract.1(dpp16), red_op(extract.0(dpp16), x), x)
            const ValueId cond = strip_copy(m, d.args[0]);
            if (cond && m.insts[cond].op == Op::Extract && m.insts[cond].sub == 1 && m.insts[cond].args[0] &&
                m.insts[m.insts[cond].args[0]].op == Op::Dpp16) {
                visited.insert(cond);
                stk.push_back(d.args[1]);
                stk.push_back(d.args[2]);
            } else {
                leaves.insert(cur);
                visited.erase(cur);
            }
        } else if (d.op == Op::PermLaneX16 && d.sub == 0) {
            uint32_t slo = 0, shi = 0;
            bool all1 = false;
            if (!m.is_const32(d.args[2], slo) || !m.is_const32(d.args[3], shi) || d.extra.empty() ||
                !m.is_const_mask(d.extra[0], all1) || !all1)
                return false;
            stk.push_back(d.args[1]);
        } else if (d.op == Op::DsSwizzle) {
            bool all1 = false;
            if (!m.is_const_mask(d.args[1], all1) || !all1)
                return false;
            stk.push_back(d.args[0]);
        } else if (d.op == Op::ReadLane) {
            uint32_t cl = 0;
            if (!m.is_const32(d.args[1], cl))
                return false;
            stk.push_back(d.args[0]);
        } else {
            leaves.insert(cur);
            visited.erase(cur);
        }
    }

    if (leaves.size() != 1)
        return false;
    const ValueId leaf = *leaves.begin();

    // Verify exact lane coverage by simulating lane sets across `visited` from `leaf` to `start_vec`.
    const uint32_t nlanes = (m.stage == Stage::pixel) ? 4u : uint32_t(m.wave);
    const uint64_t want_mask = (nlanes == 64u) ? ~0ull : ((1ull << nlanes) - 1ull);
    const uint32_t sim_lanes = uint32_t(m.wave);

    // Check if leaf is `select(exec_b1, my_val, ident)` (so outside lanes in pixel quad hold ident).
    ValueId exec_b1 = 0;
    ValueId my_val = leaf;
    bool outside_holds_ident = false;
    {
        const ValueId lf = strip_copy_bitcast(m, leaf);
        if (lf && m.insts[lf].op == Op::Select) {
            const IrInst& si = m.insts[lf];
            uint32_t c_false = 0, c_true = 0;
            auto is_ident = [&](ValueId v, uint32_t& out_c) {
                const ValueId u = strip_copy_bitcast(m, v);
                return u && m.is_const32(u, out_c) && out_c == ident;
            };
            if (is_ident(si.args[2], c_false)) {
                exec_b1 = strip_copy(m, si.args[0]);
                my_val = si.args[1];
                outside_holds_ident = (m.stage != Stage::pixel) || b1_outside_zero(m, exec_b1);
            } else if (is_ident(si.args[1], c_true)) {
                // Inverted select: select(cond, ident, my_val) — skip for now unless LNot.
                return false;
            }
        }
    }

    // Track per-lane coverage (bit l set => lane l's leaf value is combined) and outside-badness (bit set => lane
    // holds a non-identity value from outside 0..3 in pixel quad model).
    struct SimState {
        std::array<uint64_t, 64> cov{};
        uint64_t bad_out = 0; // lanes that may hold non-identity data from outside 0..nlanes-1
    };
    std::unordered_map<ValueId, SimState> sim;
    {
        SimState ls;
        for (uint32_t l = 0; l < sim_lanes; l++) {
            if (l < nlanes)
                ls.cov[l] = 1ull << l;
            else if (!outside_holds_ident)
                ls.bad_out |= 1ull << l;
        }
        sim[leaf] = ls;
    }

    std::function<bool(ValueId, SimState&)> eval_sim = [&](ValueId v, SimState& res) -> bool {
        if (auto it = sim.find(v); it != sim.end()) {
            res = it->second;
            return true;
        }
        if (!visited.count(v))
            return false;
        const IrInst& d = m.insts[v];
        if (d.op == Op::Copy || d.op == Op::Bitcast) {
            if (!eval_sim(d.args[0], res))
                return false;
        } else if (d.op == red_op) {
            SimState a, b;
            if (!eval_sim(d.args[0], a) || !eval_sim(d.args[1], b))
                return false;
            res.bad_out = a.bad_out | b.bad_out;
            for (uint32_t l = 0; l < sim_lanes; l++)
                res.cov[l] = a.cov[l] | b.cov[l];
        } else if (d.op == Op::Dpp8) {
            SimState a;
            if (!eval_sim(d.args[0], a))
                return false;
            res.bad_out = 0;
            for (uint32_t l = 0; l < sim_lanes; l++) {
                const uint32_t sl = dpp8_source(d.imm, l);
                res.cov[l] = a.cov[sl];
                if ((a.bad_out >> sl) & 1ull)
                    res.bad_out |= 1ull << l;
            }
        } else if (d.op == Op::Extract && d.sub == 0 && d.args[0] && m.insts[d.args[0]].op == Op::Dpp16) {
            const IrInst& d16 = m.insts[d.args[0]];
            const uint32_t ctrl = dpp16_ctrl(d16.imm);
            if (dpp16_row_mask(d16.imm) != 0xf || dpp16_bank_mask(d16.imm) != 0xf)
                return false;
            SimState a;
            if (!eval_sim(d16.args[0], a))
                return false;
            res.bad_out = 0;
            for (uint32_t l = 0; l < sim_lanes; l++) {
                const int sl = dpp16_source(ctrl, l);
                if (sl == -2)
                    return false;
                if (sl < 0) {
                    res.cov[l] = 0;
                    if (ident != 0)
                        res.bad_out |= 1ull << l;
                } else {
                    res.cov[l] = a.cov[uint32_t(sl)];
                    if ((a.bad_out >> uint32_t(sl)) & 1ull)
                        res.bad_out |= 1ull << l;
                }
            }
        } else if (d.op == Op::LaneSelect) {
            // DPP16 write_ok select: for row_mask=0xf, bank_mask=0xf, bound_ctrl=1, write_ok is true for all lanes.
            const ValueId cond = strip_copy(m, d.args[0]);
            const IrInst& d16 = m.insts[m.insts[cond].args[0]];
            if (dpp16_row_mask(d16.imm) != 0xf || dpp16_bank_mask(d16.imm) != 0xf || !dpp16_bound_ctrl(d16.imm))
                return false;
            if (!eval_sim(d.args[1], res))
                return false;
        } else if (d.op == Op::PermLaneX16) {
            uint32_t slo = 0, shi = 0;
            m.is_const32(d.args[2], slo);
            m.is_const32(d.args[3], shi);
            SimState a;
            if (!eval_sim(d.args[1], a))
                return false;
            res.bad_out = 0;
            for (uint32_t l = 0; l < sim_lanes; l++) {
                const uint32_t sl = permlanex16_source(slo, shi, l);
                res.cov[l] = a.cov[sl];
                if ((a.bad_out >> sl) & 1ull)
                    res.bad_out |= 1ull << l;
            }
        } else if (d.op == Op::DsSwizzle) {
            SimState a;
            if (!eval_sim(d.args[0], a))
                return false;
            res.bad_out = 0;
            const uint32_t off = uint32_t(d.imm & 0xffffu);
            for (uint32_t l = 0; l < sim_lanes; l++) {
                const uint32_t sl = swizzle_source(off, l);
                res.cov[l] = a.cov[sl];
                if ((a.bad_out >> sl) & 1ull)
                    res.bad_out |= 1ull << l;
            }
        } else if (d.op == Op::ReadLane) {
            uint32_t cl = 0;
            m.is_const32(d.args[1], cl);
            cl &= uint32_t(m.wave - 1);
            SimState a;
            if (!eval_sim(d.args[0], a))
                return false;
            const uint64_t cv = a.cov[cl];
            const bool bad = ((a.bad_out >> cl) & 1ull) != 0;
            res.bad_out = bad ? ~0ull : 0ull;
            for (uint32_t l = 0; l < sim_lanes; l++)
                res.cov[l] = cv;
        } else {
            return false;
        }
        sim[v] = res;
        return true;
    };

    SimState final_st;
    if (!eval_sim(start_vec, final_st))
        return false;
    // Root reads lane 0: lane 0 must cover every lane in 0..nlanes-1 and not pull in any non-identity outside lane!
    if (final_st.cov[0] != want_mask || (final_st.bad_out & 1ull) != 0)
        return false;

    out.red_op = red_op;
    out.identity = ident;
    out.root_result = root_id;
    out.final_vec = start_vec;
    out.masked_val = leaf;
    out.my_val = my_val;
    out.exec_b1 = exec_b1;
    out.block = blk;
    out.chain_ops = std::move(visited);
    out.chain_ops.insert(root_id);
    return true;
}

std::vector<WaveReduction> Unscalarizer::find_reductions() const {
    std::vector<WaveReduction> out;
    for (BlockId b : m.rpo) {
        if (m.blocks[b].dead)
            continue;
        for (ValueId id : m.blocks[b].body) {
            WaveReduction wr;
            if (match_reduction(id, wr))
                out.push_back(std::move(wr));
        }
    }
    return out;
}

// Compute pixel quad-uniformity on active lanes (`all4_lanes = false`: covered lanes where MaskEntry is true;
// `all4_lanes = true`: ALL 4 lanes of every launched pixel quad, covered AND helpers alike!), including hardware 2x2
// quad-aligned FragCoord tile coordinates (`floor(FragCoord.xy * 2^-k)` for 1 <= k <= 23, `uint(FragCoord.xy) >> k`
// for k >= 1, `uint(FragCoord.xy) & ~1`, and `floor((float(uint(FragCoord.xy)) + 0.5) * 2^-k)`).
std::vector<uint8_t> Unscalarizer::compute_pixel_quad_uniform(bool all4_lanes) const {
    const size_t ni = m.insts.size();
    std::vector<uint8_t> qu(ni, 0);

    auto strip_entry_sel = [&](ValueId v) -> ValueId {
        for (int d = 0; d < 16 && v && v < ni; d++) {
            const IrInst& ii = m.insts[v];
            if (ii.op == Op::Copy || ii.op == Op::Bitcast) {
                v = ii.args[0];
            } else if ((ii.op == Op::LaneSelect || ii.op == Op::Select) &&
                       (all4_lanes ? b1_is_all4_true(m, ii.args[0])
                                   : (m.v_exec_init && b1_implies_pred_under_mask(m.v_exec_init, 0, ii.args[0])))) {
                v = ii.args[1];
            } else {
                break;
            }
        }
        return v;
    };
    auto is_frag_xy_raw = [&](ValueId v) -> bool {
        v = strip_entry_sel(v);
        if (!v || m.insts[v].op != Op::Entry)
            return false;
        const uint64_t imm = m.insts[v].imm;
        return entry_kind(imm) == EntryKind::FragCoord && entry_index(imm) <= 1u;
    };
    auto is_frag_xy_u32 = [&](ValueId v) -> bool {
        v = strip_entry_sel(v);
        if (!v)
            return false;
        const Op op = m.insts[v].op;
        return (op == Op::CvtU32F32 || op == Op::CvtI32F32) && is_frag_xy_raw(m.insts[v].args[0]);
    };
    // Recognizes FragCoord.xy (2q+0.5 or 2q+1.5), float(uint(FragCoord.xy)) (2q or 2q+1), or
    // float(uint(FragCoord.xy)) + 0.5 (2q+0.5 or 2q+1.5): all lie in [2q, 2q+2) for even 2q, so dividing by 2^k
    // (k >= 1) and truncating to u32/i32 produces floor(q / 2^(k-1)) identically across all 4 quad corners!
    auto is_frag_xy_f32 = [&](ValueId v) -> bool {
        v = strip_entry_sel(v);
        if (!v)
            return false;
        if (is_frag_xy_raw(v))
            return true;
        const IrInst& d = m.insts[v];
        if ((d.op == Op::CvtF32U32 || d.op == Op::CvtF32I32) && is_frag_xy_u32(d.args[0]))
            return true;
        if (d.op == Op::FAdd) {
            uint32_t c = 0;
            auto is_half = [&](ValueId a) {
                return m.is_const32(strip_copy_bitcast(m, a), c) && c == 0x3f000000u; // +0.5f
            };
            auto is_int_frag = [&](ValueId a) {
                a = strip_entry_sel(a);
                return a && (m.insts[a].op == Op::CvtF32U32 || m.insts[a].op == Op::CvtF32I32) &&
                       is_frag_xy_u32(m.insts[a].args[0]);
            };
            if ((is_half(d.args[0]) && is_int_frag(d.args[1])) || (is_half(d.args[1]) && is_int_frag(d.args[0])))
                return true;
        }
        return false;
    };
    auto is_frag_tile_coord = [&](ValueId id) -> bool {
        const IrInst& d = m.insts[id];
        if (d.op == Op::CvtU32F32 || d.op == Op::CvtI32F32) {
            const ValueId s = strip_entry_sel(d.args[0]);
            if (!s)
                return false;
            const IrInst& si = m.insts[s];
            if (si.op == Op::FMul || si.op == Op::FMulLegacy) {
                uint32_t c = 0;
                if (is_frag_xy_f32(si.args[0]) && m.is_const32(strip_copy_bitcast(m, si.args[1]), c) &&
                    is_exact_inv_pow2_f32(c))
                    return true;
                if (is_frag_xy_f32(si.args[1]) && m.is_const32(strip_copy_bitcast(m, si.args[0]), c) &&
                    is_exact_inv_pow2_f32(c))
                    return true;
            }
        }
        if (d.op == Op::ILShr && is_frag_xy_u32(d.args[0])) {
            uint32_t sh = 0;
            if (m.is_const32(d.args[1], sh) && (sh & 31u) >= 1u)
                return true;
        }
        if (d.op == Op::IAnd) {
            uint32_t mask = 0;
            if (is_frag_xy_u32(d.args[0]) && m.is_const32(d.args[1], mask) && (mask & 1u) == 0)
                return true;
            if (is_frag_xy_u32(d.args[1]) && m.is_const32(d.args[0], mask) && (mask & 1u) == 0)
                return true;
        }
        return false;
    };

    auto is_leaf = [&](ValueId id) -> bool {
        const IrInst& d = m.insts[id];
        if (d.scope >= Scope::Quad)
            return true;
        if (is_frag_tile_coord(id))
            return true;
        switch (d.op) {
        case Op::Const32:
        case Op::Const64:
        case Op::ConstBool:
        case Op::GetPc64:
        case Op::MaskConst:
        case Op::MaskWqm:
        case Op::MaskAny:
        case Op::MaskEq:
        case Op::MaskNe:
        case Op::MaskPopCount:
        case Op::MaskFirstOne:
        case Op::MaskLo:
        case Op::MaskHi:
        case Op::ReadFirstLane:
        case Op::ReadLane:
        case Op::WorkgroupAny:
        case Op::InterpMov:
            return true;
        case Op::MaskLaneBit:
            return all4_lanes ? is_all4_active_mask(m, d.args[0])
                              : (m.v_exec_init && mask_sub_mask(m, m.v_exec_init, d.args[0]));
        case Op::Entry:
            return is_quad_uniform_entry(entry_kind(d.imm));
        default:
            return false;
        }
    };

    // Greatest fixed point: mark all capable values 1, then iterate to fixpoint.
    auto is_capable = [&](ValueId id) -> bool {
        const IrInst& d = m.insts[id];
        if (is_leaf(id) || is_pure_alu_op(d.op) || d.op == Op::Extract || d.op == Op::Phi)
            return true;
        if (all4_lanes && (d.op == Op::LaneSelect || d.op == Op::Select))
            return true;
        switch (d.op) {
        case Op::SLoad:
        case Op::SBufferLoad:
        case Op::UboLoad:
            return !(d.flags & (IF_Glc | IF_Dlc));
        case Op::BufLoad:
        case Op::BufLoadFmt:
        case Op::GlobalLoad:
        case Op::ImgLoad:
        case Op::ImgGetResinfo:
            return mem_store_free && !(d.flags & (IF_Glc | IF_Dlc));
        case Op::ImgSample:
            return img_store_free && !(d.flags & (IF_Glc | IF_Dlc)) && !is_implicit_lod_sample(d);
        default:
            return false;
        }
    };

    for (size_t i = 1; i < ni; i++) {
        if (!(m.insts[i].flags & IF_Dead) && is_capable(ValueId(i)))
            qu[i] = 1;
    }

    auto eval_qu = [&](ValueId id) -> bool {
        if (is_leaf(id))
            return true;
        const IrInst& d = m.insts[id];
        if (d.op == Op::Phi) {
            if (d.extra.empty())
                return false;
            for (size_t k = 0; k + 1 < d.extra.size(); k += 2)
                if (!d.extra[k] || !qu[d.extra[k]])
                    return false;
            return true;
        }
        if (d.op == Op::LaneSelect || d.op == Op::Select) {
            if (all4_lanes && b1_is_all4_true(m, d.args[0]))
                return d.args[1] && qu[d.args[1]];
            return d.args[0] && d.args[1] && d.args[2] && qu[d.args[0]] && qu[d.args[1]] && qu[d.args[2]];
        }
        // For predicated read-only loads (ImgLoad, ImgSample, BufLoad, GlobalLoad):
        // - In `all4_lanes` mode: exec_b1 must ALSO be quad-uniform on all 4 lanes (so all 4 lanes load identically or
        //   all 4 skip identically!).
        // - In covered-lanes mode: we check data/addr operands only here and gate use on active_b1 + Case-1 arm check!
        if (d.op == Op::ImgLoad || d.op == Op::ImgSample || d.op == Op::ImgGetResinfo) {
            // args[0] is exec_b1; extra holds coords + descriptors! Look through LaneSelect predicated by exec_b1.
            const ValueId ex = d.args[0];
            if (all4_lanes && ex && !qu[ex])
                return false;
            for (ValueId a : d.extra) {
                if (!a)
                    continue;
                ValueId cur = strip_copy_bitcast(m, a);
                while (cur && (m.insts[cur].op == Op::LaneSelect || m.insts[cur].op == Op::Select) && ex &&
                       b1_imp_b1(m, ex, m.insts[cur].args[0])) {
                    cur = strip_copy_bitcast(m, m.insts[cur].args[1]);
                }
                if (!cur || !qu[cur])
                    return false;
            }
            return true;
        }
        if (d.op == Op::BufLoad || d.op == Op::BufLoadFmt) {
            for (ValueId a : d.args)
                if (a && !qu[a])
                    return false;
            // extra[0..2] = vidx, voff, soff; extra[3] = exec_b1
            for (size_t k = 0; k < 3 && k < d.extra.size(); k++)
                if (d.extra[k] && !qu[d.extra[k]])
                    return false;
            if (all4_lanes && d.extra.size() > 3 && d.extra[3] && !qu[d.extra[3]])
                return false;
            return true;
        }
        if (d.op == Op::SLoad) {
            // args[0..2] = addr_lo, addr_hi, off; args[3] = optional exec_b1 (predicate only).
            for (int k = 0; k < 3; k++)
                if (d.args[k] && !qu[d.args[k]])
                    return false;
            if (all4_lanes && d.args[3] && !qu[d.args[3]])
                return false;
            return true;
        }
        if (d.op == Op::GlobalLoad) {
            for (ValueId a : d.args)
                if (a && !qu[a])
                    return false;
            return true;
        }
        for (ValueId a : d.args)
            if (a && !qu[a])
                return false;
        for (ValueId a : d.extra)
            if (a && !qu[a])
                return false;
        return true;
    };

    for (bool changed = true; changed;) {
        changed = false;
        for (size_t i = 1; i < ni; i++) {
            if (qu[i] && !eval_qu(ValueId(i))) {
                qu[i] = 0;
                changed = true;
            }
        }
    }
    return qu;
}

bool Unscalarizer::is_qu_under_b1(ValueId v, ValueId active_b1, const std::vector<uint8_t>& qu, int depth) const {
    if (!v || depth > kMaxDepth)
        return false;
    v = strip_copy_bitcast(m, v);
    if (qu[v])
        return true;
    const IrInst& d = m.insts[v];
    if ((d.op == Op::LaneSelect || d.op == Op::Select) && active_b1 && b1_imp_b1(m, active_b1, d.args[0]))
        return is_qu_under_b1(d.args[1], active_b1, qu, depth + 1);
    if (is_pure_alu_op(d.op) && d.extra.empty()) {
        bool any = false;
        for (ValueId a : d.args) {
            if (!a)
                continue;
            any = true;
            if (!is_qu_under_b1(a, active_b1, qu, depth + 1))
                return false;
        }
        return any;
    }
    return false;
}

// Verify that a Case-1 single-entry diamond arm (`arm_blks` skipping to `skip_target` under `guard_mask`) is 100%
// sound per-lane (IF_PerLane) once all ops in `ignore_ops` are erased!
bool Unscalarizer::check_case1_arm_per_lane(BlockId br_blk, ValueId guard_mask, const std::vector<BlockId>& arm_blks,
                                            BlockId skip_target, const std::unordered_set<ValueId>& ignore_ops) const {
    const size_t nb = m.blocks.size();
    const std::vector<uint8_t> live = compute_live_values(m);
    std::vector<uint8_t> in_arm(nb, 0);
    for (BlockId x : arm_blks)
        in_arm[x] = 1;

    // 1. Every exit from arm_blks must target skip_target.
    for (BlockId x : arm_blks) {
        if (m.blocks[x].succs.empty())
            return false;
        for (BlockId s : m.blocks[x].succs)
            if (!in_arm[s] && s != skip_target)
                return false;
    }

    // 2. No side effects, no implicit-LOD samples, no non-ignored cross-lane ops, and every live MaskAny inside the
    //    arm must itself be a Case-1 single-entry diamond!
    for (BlockId x : arm_blks) {
        for (ValueId id : m.blocks[x].body) {
            const IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || !live[id] || ignore_ops.count(id))
                continue;
            if (is_side_effect_op(ins.op) || is_implicit_lod_sample(ins) || is_cross_lane_op(ins.op) ||
                (ins.flags & (IF_LdsSyncWorkgroup | IF_LdsSyncSubgroup)))
                return false;
            if (ins.op == Op::MaskAny) {
                bool cm = false;
                if (m.is_const_mask(ins.args[0], cm))
                    continue;
                // Must be consumed solely by this block's CondBranch (or single-use LNot -> CondBranch) as either
                // a Case-1 active-arm diamond OR a Case-2 monotone-exec natural loop!
                const ValueId tm_id = m.blocks[x].term;
                if (!tm_id || m.insts[tm_id].op != Op::CondBranch)
                    return false;
                const IrInst& tm = m.insts[tm_id];
                ValueId c = tm.args[0];
                bool inv = false;
                if (c && m.insts[c].op == Op::LNot && users[c].size() == 1) {
                    c = m.insts[c].args[0];
                    inv = true;
                }
                if (c != id || users[id].size() != 1)
                    return false;
                const BlockId nz = inv ? cbranch_fall(tm.imm) : cbranch_taken(tm.imm);
                const BlockId z = inv ? cbranch_taken(tm.imm) : cbranch_fall(tm.imm);
                const ValueId inner_m = ins.args[0];
                auto strip_off = [&](ValueId v, ValueId M) {
                    for (int g0 = 0; v && g0 < 32; g0++) {
                        const IrInst& ii = m.insts[v];
                        if (ii.op == Op::Copy || ii.op == Op::Bitcast)
                            v = ii.args[0];
                        else if ((ii.op == Op::LaneSelect || ii.op == Op::Select) && b1_imp_mask(m, ii.args[0], M))
                            v = ii.args[2];
                        else
                            break;
                    }
                    return v;
                };
                std::function<bool(ValueId, ValueId, ValueId, const std::vector<uint8_t>&, std::vector<ValueId>&, int)>
                    agrees = [&](ValueId v, ValueId vs, ValueId M, const std::vector<uint8_t>& set,
                                 std::vector<ValueId>& vis, int dp) -> bool {
                    if (dp > 32 || vis.size() > 256)
                        return false;
                    const ValueId rv = strip_off(v, M);
                    const ValueId rs = strip_off(vs, M);
                    if (rv == rs)
                        return true;
                    uint32_t c1 = 0, c2 = 0;
                    if (m.is_const32(rv, c1) && m.is_const32(rs, c2) && c1 == c2)
                        return true;
                    if (rv && rs && m.insts[rv].ty == Ty::B1 && m.insts[rs].ty == Ty::B1 && b1_imp_mask(m, rv, M) &&
                        b1_imp_mask(m, rs, M))
                        return true;
                    if (rv && m.insts[rv].op == Op::Phi && set[m.insts[rv].block]) {
                        if (std::find(vis.begin(), vis.end(), rv) != vis.end())
                            return true;
                        vis.push_back(rv);
                        const IrInst& pi = m.insts[rv];
                        for (size_t k = 0; k + 1 < pi.extra.size(); k += 2)
                            if (!agrees(pi.extra[k], rs, M, set, vis, dp + 1))
                                return false;
                        return true;
                    }
                    return false;
                };

                const bool is_loop_trampoline = nz < nb && !m.blocks[nz].dead && m.blocks[nz].preds.size() == 1 &&
                                                m.blocks[nz].preds[0] == x && m.blocks[nz].succs.size() == 1 &&
                                                m.blocks[nz].phis.empty() && g.is_back(nz, m.blocks[nz].succs[0]);

                if (g.is_back(x, nz) || is_loop_trampoline || m.blocks[nz].preds.size() != 1 || !g.dominates(x, nz)) {
                    // Case 2: single-entry, single-exit monotone-exec natural loop inside arm_blks.
                    BlockId H = ~0u, L_back = ~0u;
                    if (g.is_back(x, nz)) {
                        H = nz;
                        L_back = x;
                    } else if (is_loop_trampoline) {
                        H = m.blocks[nz].succs[0];
                        L_back = nz;
                    }
                    if (H == ~0u || !in_arm[H] || !g.blocks[H].header || m.blocks[H].preds.size() != 2)
                        return false;
                    std::vector<BlockId> loop_blks{H};
                    std::vector<uint8_t> in_loop(nb, 0);
                    in_loop[H] = 1;
                    std::vector<BlockId> lstk;
                    if (L_back != H) {
                        in_loop[L_back] = 1;
                        loop_blks.push_back(L_back);
                        lstk.push_back(L_back);
                    }
                    while (!lstk.empty()) {
                        const BlockId u = lstk.back();
                        lstk.pop_back();
                        for (BlockId p : m.blocks[u].preds) {
                            if (!m.blocks[p].dead && !in_loop[p]) {
                                in_loop[p] = 1;
                                loop_blks.push_back(p);
                                lstk.push_back(p);
                            }
                        }
                    }
                    if (!in_loop[x] || in_loop[z])
                        return false;
                    for (BlockId y : loop_blks) {
                        if (!in_arm[y])
                            return false;
                        if (y != H)
                            for (BlockId p : m.blocks[y].preds)
                                if (!m.blocks[p].dead && !in_loop[p])
                                    return false;
                        if (m.blocks[y].succs.empty())
                            return false;
                        for (BlockId s : m.blocks[y].succs)
                            if (!m.blocks[s].dead && !in_loop[s] && !(y == x && s == z))
                                return false;
                    }
                    ValueId M_hdr = 0;
                    for (ValueId pid : m.blocks[H].phis) {
                        const IrInst& pins = m.insts[pid];
                        if ((pins.flags & IF_Dead) || pins.ty != Ty::Mask)
                            continue;
                        for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                            if (pins.extra[k + 1] == L_back &&
                                strip_copy_bitcast(m, pins.extra[k]) == strip_copy_bitcast(m, inner_m)) {
                                M_hdr = pid;
                                break;
                            }
                        }
                        if (M_hdr)
                            break;
                    }
                    if (!M_hdr || !mask_sub_mask(m, inner_m, M_hdr))
                        return false;
                    std::unordered_set<ValueId> ok_exit;
                    ok_exit.insert(strip_copy_bitcast(m, inner_m));
                    for (ValueId pid : m.blocks[H].phis) {
                        const IrInst& pins = m.insts[pid];
                        if ((pins.flags & IF_Dead) || !live[pid])
                            continue;
                        ValueId v_back = 0;
                        for (size_t k = 0; k + 1 < pins.extra.size(); k += 2)
                            if (pins.extra[k + 1] == L_back)
                                v_back = pins.extra[k];
                        if (!v_back)
                            return false;
                        if (pins.ty == Ty::Mask) {
                            if (pid != M_hdr && v_back != pid &&
                                !(mask_sub_mask(m, v_back, M_hdr) && mask_sub_mask(m, pid, M_hdr)))
                                return false;
                        } else {
                            std::vector<ValueId> vis;
                            if (!agrees(v_back, pid, M_hdr, in_loop, vis, 0))
                                return false;
                        }
                        ok_exit.insert(strip_copy_bitcast(m, v_back));
                        if (strip_copy_bitcast(m, v_back) == pid) {
                            ok_exit.insert(pid);
                        } else if (pins.ty != Ty::Mask) {
                            std::vector<ValueId> vis;
                            if (agrees(v_back, pid, inner_m, in_loop, vis, 0))
                                ok_exit.insert(pid);
                        }
                    }
                    for (BlockId y : loop_blks) {
                        auto check_def = [&](ValueId def_id) -> bool {
                            if ((m.insts[def_id].flags & IF_Dead) || !live[def_id])
                                return true;
                            for (ValueId uid : users[def_id]) {
                                if ((m.insts[uid].flags & IF_Dead) || !live[uid])
                                    continue;
                                const BlockId ub = m.insts[uid].block;
                                if (ub < nb && !in_loop[ub] && !ok_exit.count(strip_copy_bitcast(m, def_id)))
                                    return false;
                            }
                            return true;
                        };
                        for (ValueId pid : m.blocks[y].phis)
                            if (!check_def(pid))
                                return false;
                        for (ValueId bid : m.blocks[y].body)
                            if (!check_def(bid))
                                return false;
                    }
                    continue;
                }
                // Check inner arm exits all target z and inner join Phis agree off inner mask.
                std::vector<BlockId> inner_arm;
                std::vector<uint8_t> in_inner(nb, 0);
                std::vector<BlockId> dstk{nz};
                while (!dstk.empty()) {
                    const BlockId y = dstk.back();
                    dstk.pop_back();
                    if (y == x || m.blocks[y].dead || in_inner[y])
                        continue;
                    in_inner[y] = 1;
                    inner_arm.push_back(y);
                    for (BlockId ch : dom_children[y])
                        dstk.push_back(ch);
                }
                for (BlockId y : inner_arm) {
                    if (m.blocks[y].succs.empty())
                        return false;
                    for (BlockId s : m.blocks[y].succs)
                        if (!in_inner[s] && s != z)
                            return false;
                }
                if (z < nb && !m.blocks[z].dead && !in_inner[z]) {
                    for (ValueId pid : m.blocks[z].phis) {
                        const IrInst& pins = m.insts[pid];
                        if ((pins.flags & IF_Dead) || !live[pid])
                            continue;
                        bool has_in = false;
                        ValueId v_skip = 0;
                        for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                            const BlockId pr = pins.extra[k + 1];
                            if (in_inner[pr])
                                has_in = true;
                            else if (pr == x)
                                v_skip = pins.extra[k];
                        }
                        if (!has_in)
                            continue;
                        if (!v_skip)
                            return false;
                        for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                            if (!in_inner[pins.extra[k + 1]])
                                continue;
                            if (pins.ty == Ty::Mask) {
                                if (pins.extra[k] != v_skip)
                                    return false;
                            } else {
                                std::vector<ValueId> vis;
                                if (!agrees(pins.extra[k], v_skip, inner_m, in_inner, vis, 0))
                                    return false;
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Every live Phi at skip_target receiving from arm_blks must agree with br_blk's value off guard_mask.
    auto strip_off = [&](ValueId v, ValueId M) {
        for (int g0 = 0; v && g0 < 32; g0++) {
            const IrInst& ii = m.insts[v];
            if (ii.op == Op::Copy || ii.op == Op::Bitcast)
                v = ii.args[0];
            else if ((ii.op == Op::LaneSelect || ii.op == Op::Select) && b1_imp_mask(m, ii.args[0], M))
                v = ii.args[2];
            else
                break;
        }
        return v;
    };
    std::function<bool(ValueId, ValueId, std::vector<ValueId>&, int)> agrees =
        [&](ValueId v, ValueId vs, std::vector<ValueId>& vis, int dp) -> bool {
        if (dp > 32 || vis.size() > 256)
            return false;
        const ValueId rv = strip_off(v, guard_mask);
        const ValueId rs = strip_off(vs, guard_mask);
        if (rv == rs)
            return true;
        uint32_t c1 = 0, c2 = 0;
        if (m.is_const32(rv, c1) && m.is_const32(rs, c2) && c1 == c2)
            return true;
        if (rv && m.insts[rv].op == Op::Phi && in_arm[m.insts[rv].block]) {
            if (std::find(vis.begin(), vis.end(), rv) != vis.end())
                return true;
            vis.push_back(rv);
            const IrInst& pi = m.insts[rv];
            for (size_t k = 0; k + 1 < pi.extra.size(); k += 2)
                if (!agrees(pi.extra[k], rs, vis, dp + 1))
                    return false;
            return true;
        }
        return false;
    };

    if (skip_target < nb && !m.blocks[skip_target].dead && !in_arm[skip_target]) {
        for (ValueId pid : m.blocks[skip_target].phis) {
            const IrInst& pins = m.insts[pid];
            if ((pins.flags & IF_Dead) || !live[pid])
                continue;
            bool has_in = false;
            ValueId v_skip = 0;
            for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                const BlockId pr = pins.extra[k + 1];
                if (in_arm[pr])
                    has_in = true;
                else if (pr == br_blk)
                    v_skip = pins.extra[k];
            }
            if (!has_in)
                continue;
            if (!v_skip)
                return false;
            for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                if (!in_arm[pins.extra[k + 1]])
                    continue;
                if (pins.ty == Ty::Mask) {
                    if (pins.extra[k] != v_skip)
                        return false;
                } else {
                    std::vector<ValueId> vis;
                    if (!agrees(pins.extra[k], v_skip, vis, 0))
                        return false;
                }
            }
        }
    }
    return true;
}

bool Unscalarizer::run_pixel_quad_reduction_elim(PassStats* st) {
    if (m.compute_shell || m.stage != Stage::pixel)
        return false;

    rebuild_tables();
    const std::vector<WaveReduction> reds = find_reductions();
    if (reds.empty())
        return false;

    const std::vector<uint8_t> qu = compute_pixel_quad_uniform(/*all4_lanes=*/false);
    const std::vector<uint8_t> qu_all4 = compute_pixel_quad_uniform(/*all4_lanes=*/true);
    const size_t nb = m.blocks.size();

    // Find all candidate reductions whose my_val is quad-uniform on active lanes of exec_b1 (or on all 4 quad lanes).
    std::vector<uint8_t> red_qu(reds.size(), 0);
    std::vector<uint8_t> red_all4(reds.size(), 0);
    bool any_cand = false;
    for (size_t i = 0; i < reds.size(); i++) {
        const WaveReduction& R = reds[i];
        if (is_qu_under_b1(R.my_val, R.exec_b1, qu)) {
            red_qu[i] = 1;
            any_cand = true;
        }
        const ValueId mv = strip_copy_bitcast(m, R.my_val);
        if (mv && qu_all4[mv]) {
            red_all4[i] = 1;
            any_cand = true;
        }
    }
    if (!any_cand)
        return false;

    // Group candidate reductions by their enclosing Case-1 guard branch (if needed) or unconditional quad-uniformity.
    std::vector<ValueId> rep(m.insts.size(), 0);
    bool changed = false;

    auto ensure_u32 = [&](ValueId v, BlockId blk, ValueId before_id) -> ValueId {
        if (m.insts[v].ty == Ty::U32)
            return v;
        if (m.insts[v].op == Op::Bitcast && m.insts[m.insts[v].args[0]].ty == Ty::U32)
            return m.insts[v].args[0];
        IrInst bc{};
        bc.op = Op::Bitcast;
        bc.ty = Ty::U32;
        bc.block = blk;
        bc.args[0] = v;
        bc.orig_pc = m.insts[before_id].orig_pc;
        const ValueId bcid = ValueId(m.insts.size());
        m.insts.push_back(bc);
        auto& bd = m.blocks[blk].body;
        bd.insert(std::find(bd.begin(), bd.end(), before_id), bcid);
        rep.resize(m.insts.size(), 0);
        return bcid;
    };

    auto commit_reduction = [&](const WaveReduction& R) {
        const ValueId u_val = ensure_u32(R.my_val, R.block, R.root_result);
        rep[R.root_result] = u_val;
        m.insts[R.root_result].flags |= IF_Dead;
        // Also redirect final_vec -> u_val (on every active lane, final_vec == u_val identically!).
        if (R.final_vec != R.root_result) {
            rep[R.final_vec] = u_val;
            m.insts[R.final_vec].flags |= IF_Dead;
        }
        changed = true;
        if (st)
            st->unscalarized_quad_red++;
    };

    // Helper: true when `(MaskEntry & guard_b1) => pred` (checked structurally without creating IR).
    std::function<bool(ValueId, ValueId, int)> entry_and_guard_implies = [&](ValueId guard_b1, ValueId pred,
                                                                             int depth) -> bool {
        if (!pred || depth > 12)
            return false;
        pred = strip_copy(m, pred);
        bool c = false;
        if (m.is_const_bool(pred, c))
            return c;
        if (guard_b1 && b1_imp_b1(m, guard_b1, pred))
            return true;
        if (m.v_exec_init && mask_imp_b1(m, m.v_exec_init, pred))
            return true;
        const IrInst& pi = m.insts[pred];
        if (pi.op == Op::LAnd)
            return entry_and_guard_implies(guard_b1, pi.args[0], depth + 1) &&
                   entry_and_guard_implies(guard_b1, pi.args[1], depth + 1);
        if (pi.op == Op::LOr)
            return entry_and_guard_implies(guard_b1, pi.args[0], depth + 1) ||
                   entry_and_guard_implies(guard_b1, pi.args[1], depth + 1);
        return false;
    };

    // Case 2B-1 / 2B-3: all-4-lanes quad-uniform reduction (covered AND helper lanes hold the exact same value V, and
    // exec_b1 is guaranteed non-empty at R.block!). Sound regardless of sibling ops (including explicit
    // DPP/derivatives) in the enclosing arm because ALL 4 quad lanes already hold V identically!
    std::vector<uint8_t> done(reds.size(), 0);
    for (size_t i = 0; i < reds.size(); i++) {
        const WaveReduction& R = reds[i];
        // Collect dominating all-4-lanes-uniform non-empty guard_b1s (MaskAny(MaskFromLane(guard_b1)) dominates R.block
        // with qu_all4[guard_b1] == 1 => guard_b1 is TRUE on all 4 lanes of the quad whenever R.block executes!).
        std::vector<ValueId> dom_all4_guards;
        for (ValueId dm : dominating_nonzero_masks(R.block)) {
            const ValueId gb1 = mask_to_b1(dm);
            if (gb1 && gb1 < qu_all4.size() && qu_all4[gb1])
                dom_all4_guards.push_back(gb1);
        }
        bool my_val_all4 = (red_all4[i] != 0);
        if (!my_val_all4) {
            for (ValueId gb1 : dom_all4_guards) {
                if (is_qu_under_b1(R.my_val, gb1, qu_all4)) {
                    my_val_all4 = true;
                    break;
                }
            }
        }
        if (!my_val_all4)
            continue;

        bool exec_nonempty = (!R.exec_b1);
        if (!exec_nonempty && m.v_exec_init && mask_imp_b1(m, m.v_exec_init, R.exec_b1))
            exec_nonempty = true;
        if (!exec_nonempty) {
            for (ValueId gb1 : dom_all4_guards) {
                if (entry_and_guard_implies(gb1, R.exec_b1, 0)) {
                    exec_nonempty = true;
                    break;
                }
            }
        }
        if (exec_nonempty) {
            commit_reduction(R);
            done[i] = 1;
        }
    }

    // Case 2B-2: guarded Case-1 diamond arm containing one or more quad-uniform reductions whose exec_b1 is implied by
    // the guard mask! Check every Case-1 MaskAny branch in the module.
    for (BlockId br_blk : m.rpo) {
        const IrBlock& B = m.blocks[br_blk];
        if (B.dead || !B.term)
            continue;
        const IrInst& tm = m.insts[B.term];
        if (tm.op != Op::CondBranch)
            continue;
        if (tm.sub != BH_ExecZ && tm.sub != BH_ExecNZ && tm.sub != BH_VccZ && tm.sub != BH_VccNZ)
            continue;
        ValueId c = strip_copy(m, tm.args[0]);
        bool inv = false;
        if (c && m.insts[c].op == Op::LNot && users[c].size() == 1) {
            c = strip_copy(m, m.insts[c].args[0]);
            inv = true;
        }
        if (!c || m.insts[c].op != Op::MaskAny || users[c].size() != 1)
            continue;
        const BlockId nz_entry = inv ? cbranch_fall(tm.imm) : cbranch_taken(tm.imm);
        const BlockId skip_target = inv ? cbranch_taken(tm.imm) : cbranch_fall(tm.imm);
        if (m.blocks[nz_entry].preds.size() != 1 || !g.dominates(br_blk, nz_entry))
            continue;
        const ValueId guard_mask = strip_copy(m, m.insts[c].args[0]);
        const ValueId guard_b1 = mask_to_b1(guard_mask);

        std::vector<BlockId> arm_blks;
        std::vector<uint8_t> in_arm(nb, 0);
        std::vector<BlockId> dstk{nz_entry};
        while (!dstk.empty()) {
            const BlockId x = dstk.back();
            dstk.pop_back();
            if (x == br_blk || m.blocks[x].dead || in_arm[x])
                continue;
            in_arm[x] = 1;
            arm_blks.push_back(x);
            for (BlockId ch : dom_children[x])
                dstk.push_back(ch);
        }
        if (arm_blks.empty())
            continue;

        // Collect all remaining candidate reductions inside this arm whose active predicate is implied by guard_mask.
        std::vector<size_t> arm_reds;
        std::unordered_set<ValueId> ignore_ops;
        for (size_t i = 0; i < reds.size(); i++) {
            if (done[i] || !red_qu[i] || !in_arm[reds[i].block])
                continue;
            const WaveReduction& R = reds[i];
            if (R.exec_b1 && !b1_implies_pred_under_mask(guard_mask, guard_b1, R.exec_b1))
                continue;
            arm_reds.push_back(i);
            for (ValueId cid : R.chain_ops)
                ignore_ops.insert(cid);
        }
        if (arm_reds.empty())
            continue;

        if (!check_case1_arm_per_lane(br_blk, guard_mask, arm_blks, skip_target, ignore_ops))
            continue;

        for (size_t i : arm_reds) {
            commit_reduction(reds[i]);
            done[i] = 1;
        }
    }

    if (changed)
        apply_replacements(rep);
    return changed;
}

} // namespace xlat::ir::unscalar_detail
