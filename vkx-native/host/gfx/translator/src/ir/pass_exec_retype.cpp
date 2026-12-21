// Float-valued U32 LaneSelect/Select/Phi cluster retyping and dominator-safe Bitcast CSE (Steps 3b-3d of
// pass_exec_rbw).
#include "pass_exec_rbw_internal.h"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xlat::ir::exec_rbw_detail {

void retype_float_clusters_and_cse_bitcasts(IrModule& m, const Cfg& g, std::vector<std::vector<ValueId>>& users,
                                            std::vector<uint8_t>& escapes_shell) {
    const uint32_t nb = uint32_t(m.blocks.size());
    // 3b. Retype float-valued U32 LaneSelect / Select / Phi connected components to Ty::F32 by use.
    //     Soundness (verified by 3-device bit-exactness probe `fce80158` on llvmpipe, Radeon, and RTX 5080):
    //       Run-time values keep every bit through f32 OpSelect, OpPhi, and Function variables on all three devices,
    //       as do denormal / -0 / quiet-NaN OpConstant %float. The sole exception is signalling-NaN OpConstant %float
    //       (quieted on NVIDIA), so `is_snan32(bits)` constants are NEVER folded to Const32(F32) and instead enter
    //       via Bitcast(F32, Const32(U32, bits)).
    //     Profitability: saved > added (bitcasts removed strictly exceed bitcasts inserted).
    {
        bool has_u32_cand = false;
        for (BlockId b : m.rpo) {
            const IrBlock& B = m.blocks[b];
            if (B.dead)
                continue;
            for (ValueId pid : B.phis) {
                const IrInst& ins = m.insts[pid];
                if (!(ins.flags & IF_Dead) && ins.ty == Ty::U32) {
                    has_u32_cand = true;
                    break;
                }
            }
            if (has_u32_cand)
                break;
            for (ValueId id : B.body) {
                const IrInst& ins = m.insts[id];
                if (!(ins.flags & IF_Dead) && ins.ty == Ty::U32 && (ins.op == Op::LaneSelect || ins.op == Op::Select)) {
                    has_u32_cand = true;
                    break;
                }
            }
            if (has_u32_cand)
                break;
        }
        if (has_u32_cand) {
            build_use_lists(m, users, escapes_shell);
            const size_t ni = m.insts.size();
            std::vector<uint8_t> cand(ni, 0);
            std::vector<ValueId> cand_list;
            for (BlockId b : m.rpo) {
                const IrBlock& B = m.blocks[b];
                if (B.dead)
                    continue;
                auto try_add = [&](ValueId id) {
                    const IrInst& ins = m.insts[id];
                    if ((ins.flags & IF_Dead) || ins.ty != Ty::U32 || escapes_shell[id] || users[id].empty())
                        return;
                    if (ins.op == Op::Phi || ins.op == Op::LaneSelect || ins.op == Op::Select) {
                        cand[id] = 1;
                        cand_list.push_back(id);
                    }
                };
                for (ValueId pid : B.phis)
                    try_add(pid);
                for (ValueId id : B.body)
                    try_add(id);
            }

            // Build undirected adjacency among candidate nodes (skipping predicate edges).
            std::unordered_map<ValueId, std::vector<ValueId>> adj;
            for (ValueId id : cand_list) {
                const IrInst& ins = m.insts[id];
                auto link = [&](ValueId v) {
                    if (v && v < ni && cand[v] && v != id) {
                        adj[id].push_back(v);
                        adj[v].push_back(id);
                    }
                };
                if (ins.op == Op::Phi) {
                    for (size_t k = 0; k < ins.extra.size(); k += 2)
                        link(ins.extra[k]);
                } else {
                    link(ins.args[1]);
                    link(ins.args[2]);
                }
            }

            auto is_bc_from_f32 = [&](ValueId v) -> bool {
                return v && v < ni && m.insts[v].op == Op::Bitcast && m.insts[v].args[0] &&
                       m.insts[m.insts[v].args[0]].ty == Ty::F32;
            };
            auto is_bc_to_f32 = [&](ValueId id, ValueId u) -> bool {
                if (!u || u >= ni)
                    return false;
                const IrInst& ui = m.insts[u];
                return !(ui.flags & IF_Dead) && ui.op == Op::Bitcast && ui.ty == Ty::F32 && ui.args[0] == id;
            };

            std::vector<uint8_t> vis(ni, 0);
            std::vector<uint8_t> chosen(ni, 0);
            std::vector<ValueId> chosen_list;
            for (ValueId start : cand_list) {
                if (vis[start])
                    continue;
                std::vector<ValueId> comp;
                std::vector<ValueId> stk = {start};
                vis[start] = 1;
                while (!stk.empty()) {
                    ValueId cur = stk.back();
                    stk.pop_back();
                    comp.push_back(cur);
                    if (auto it = adj.find(cur); it != adj.end()) {
                        for (ValueId nxt : it->second) {
                            if (!vis[nxt]) {
                                vis[nxt] = 1;
                                stk.push_back(nxt);
                            }
                        }
                    }
                }
                // Score component profitability (sNaN Const32 needs an incoming Bitcast(F32, Const32(U32)), never
                // Const32(F32)).
                uint32_t saved = 0;
                uint32_t added = 0;
                std::unordered_set<ValueId> need_in_bc;
                for (ValueId id : comp) {
                    const IrInst& ins = m.insts[id];
                    auto score_in = [&](ValueId v) {
                        if (!v || v >= ni || cand[v])
                            return;
                        if (is_bc_from_f32(v)) {
                            saved++;
                        } else if (m.insts[v].op == Op::Const32 && !is_snan32(uint32_t(m.insts[v].imm))) {
                            // Exact OpConstant %float (denormals, -0, qNaNs, infs, normals all bit-exact on all 3
                            // devices).
                        } else if (m.insts[v].op == Op::Undef) {
                            // Lowers identically to +0.0f / 0u.
                        } else {
                            if (need_in_bc.insert(v).second)
                                added++;
                        }
                    };
                    if (ins.op == Op::Phi) {
                        for (size_t k = 0; k < ins.extra.size(); k += 2)
                            score_in(ins.extra[k]);
                    } else {
                        score_in(ins.args[1]);
                        score_in(ins.args[2]);
                    }
                    bool need_out_bc = false;
                    for (ValueId u : users[id]) {
                        const IrInst& ui = m.insts[u];
                        if (ui.flags & IF_Dead)
                            continue;
                        if (is_bc_to_f32(id, u)) {
                            saved++;
                        } else if (cand[u] && !((ui.op == Op::LaneSelect || ui.op == Op::Select) && ui.args[0] == id)) {
                            // Internal cluster edge.
                        } else {
                            need_out_bc = true;
                        }
                    }
                    if (need_out_bc)
                        added++;
                }
                if (saved > added) {
                    for (ValueId id : comp) {
                        chosen[id] = 1;
                        chosen_list.push_back(id);
                    }
                }
            }

            if (!chosen_list.empty()) {
                // Splice-once helper for newly inserted Bitcast(F32, v) / Bitcast(U32, id).
                std::vector<std::vector<ValueId>> head_ins(nb);
                std::unordered_map<ValueId, std::vector<ValueId>> after_ins;
                auto insert_after = [&](ValueId anchor, IrInst ni_inst) -> ValueId {
                    const IrInst anc = m.insts[anchor];
                    const bool is_entry = (anc.op == Op::Const32 || anc.op == Op::Const64 || anc.op == Op::ConstBool ||
                                           anc.op == Op::MaskConst || anc.op == Op::Entry || anc.op == Op::MaskEntry ||
                                           anc.op == Op::Undef);
                    const BlockId def_blk = is_entry ? 0 : anc.block;
                    ni_inst.block = def_blk;
                    const ValueId nid = ValueId(m.insts.size());
                    m.insts.push_back(std::move(ni_inst));
                    if (is_entry || anc.op == Op::Phi)
                        head_ins[def_blk].push_back(nid);
                    else
                        after_ins[anchor].push_back(nid);
                    return nid;
                };

                std::unordered_map<uint64_t, ValueId> undef_f32_cache;
                std::unordered_map<ValueId, ValueId> in_bc_cache;
                auto to_f32_operand = [&](ValueId v) -> ValueId {
                    if (v < ni && chosen[v])
                        return v;
                    const IrInst vi = m.insts[v]; // copy: add_entry / c32 / insert_after may reallocate m.insts!
                    if (vi.op == Op::Bitcast && vi.args[0] && m.insts[vi.args[0]].ty == Ty::F32)
                        return vi.args[0];
                    if (vi.op == Op::Const32 && !is_snan32(uint32_t(vi.imm)))
                        return m.c32(uint32_t(vi.imm), Ty::F32);
                    if (vi.op == Op::Undef) {
                        if (auto it = undef_f32_cache.find(vi.imm); it != undef_f32_cache.end())
                            return it->second;
                        IrInst nu;
                        nu.op = Op::Undef;
                        nu.ty = Ty::F32;
                        nu.imm = vi.imm;
                        nu.scope = Scope::Thread;
                        const ValueId uid = m.add_entry(nu);
                        undef_f32_cache[vi.imm] = uid;
                        return uid;
                    }
                    if (auto it = in_bc_cache.find(v); it != in_bc_cache.end())
                        return it->second;
                    IrInst bc;
                    bc.op = Op::Bitcast;
                    bc.ty = Ty::F32;
                    bc.args[0] = v;
                    bc.orig_pc = vi.orig_pc;
                    const ValueId bcid = insert_after(v, std::move(bc));
                    in_bc_cache[v] = bcid;
                    return bcid;
                };

                // Create outgoing Bitcast(U32, id) for any chosen node that still has non-F32 users.
                std::unordered_map<ValueId, ValueId> out_bc_for;
                for (ValueId id : chosen_list) {
                    bool need_out = false;
                    for (ValueId u : users[id]) {
                        const IrInst& ui = m.insts[u];
                        if (ui.flags & IF_Dead)
                            continue;
                        if (is_bc_to_f32(id, u))
                            continue;
                        if (u < ni && chosen[u] &&
                            !((ui.op == Op::LaneSelect || ui.op == Op::Select) && ui.args[0] == id))
                            continue;
                        need_out = true;
                        break;
                    }
                    if (need_out) {
                        IrInst bc;
                        bc.op = Op::Bitcast;
                        bc.ty = Ty::U32;
                        bc.args[0] = id;
                        bc.orig_pc = m.insts[id].orig_pc;
                        out_bc_for[id] = insert_after(id, std::move(bc));
                    }
                }

                // Retype chosen nodes & rewrite their inputs to F32.
                for (ValueId id : chosen_list) {
                    m.insts[id].ty = Ty::F32;
                    if (m.insts[id].op == Op::Phi) {
                        const size_t n = m.insts[id].extra.size();
                        for (size_t k = 0; k < n; k += 2) {
                            const ValueId nv = to_f32_operand(m.insts[id].extra[k]);
                            m.insts[id].extra[k] = nv;
                        }
                    } else {
                        const ValueId a1 = to_f32_operand(m.insts[id].args[1]);
                        const ValueId a2 = to_f32_operand(m.insts[id].args[2]);
                        m.insts[id].args[1] = a1;
                        m.insts[id].args[2] = a2;
                    }
                }

                // Rewrite non-F32 external users of chosen nodes to their outgoing Bitcast(U32, id).
                if (!out_bc_for.empty()) {
                    auto map_out = [&](ValueId v) -> ValueId {
                        auto it = out_bc_for.find(v);
                        return it != out_bc_for.end() ? it->second : v;
                    };
                    for (BlockId b : m.rpo) {
                        IrBlock& B = m.blocks[b];
                        if (B.dead)
                            continue;
                        for (ValueId pid : B.phis) {
                            if ((m.insts[pid].flags & IF_Dead) || (pid < ni && chosen[pid]))
                                continue;
                            auto& ex = m.insts[pid].extra;
                            for (size_t k = 0; k < ex.size(); k += 2)
                                ex[k] = map_out(ex[k]);
                        }
                        for (ValueId id : B.body) {
                            IrInst& ins = m.insts[id];
                            if (ins.flags & IF_Dead)
                                continue;
                            if (id < ni && chosen[id])
                                continue;
                            if (ins.op == Op::Bitcast && ins.ty == Ty::F32)
                                continue; // Bitcast(F32, chosen_f32) will collapse directly in simplify_bitcasts!
                            if (ins.op == Op::Bitcast && ins.ty == Ty::U32 && id >= ni)
                                continue; // Do not rewrite our own newly inserted Bitcast(U32, chosen)!
                            for (int k = 0; k < 4; k++)
                                if (ins.args[k])
                                    ins.args[k] = map_out(ins.args[k]);
                            for (ValueId& v : ins.extra)
                                if (v)
                                    v = map_out(v);
                        }
                        if (B.term) {
                            IrInst& tm = m.insts[B.term];
                            for (int k = 0; k < 4; k++)
                                if (tm.args[k])
                                    tm.args[k] = map_out(tm.args[k]);
                            for (ValueId& v : tm.extra)
                                if (v)
                                    v = map_out(v);
                        }
                    }
                }

                // Commit spliced Bitcast insertions into block bodies.
                for (BlockId b : m.rpo) {
                    IrBlock& B = m.blocks[b];
                    if (B.dead)
                        continue;
                    bool need = !head_ins[b].empty();
                    if (!need) {
                        for (ValueId id : B.body)
                            if (after_ins.count(id)) {
                                need = true;
                                break;
                            }
                    }
                    if (!need)
                        continue;
                    std::vector<ValueId> nb_body;
                    nb_body.reserve(B.body.size() + head_ins[b].size() + 16);
                    for (ValueId x : head_ins[b])
                        nb_body.push_back(x);
                    for (ValueId id : B.body) {
                        nb_body.push_back(id);
                        if (auto it = after_ins.find(id); it != after_ins.end()) {
                            for (ValueId x : it->second)
                                nb_body.push_back(x);
                        }
                    }
                    B.body.swap(nb_body);
                }

                simplify_bitcasts(m);
            }
        }
    }

    // 3c. Dominator-safe CSE of remaining Op::Bitcast(ty, src).
    {
        std::vector<ValueId> rep;
        std::unordered_map<uint64_t, std::vector<std::pair<BlockId, ValueId>>> seen_bc;
        bool any = false;
        for (BlockId b : m.rpo) {
            const IrBlock& B = m.blocks[b];
            if (B.dead)
                continue;
            for (ValueId id : B.body) {
                IrInst& ins = m.insts[id];
                if ((ins.flags & IF_Dead) || ins.op != Op::Bitcast || !ins.args[0])
                    continue;
                const uint64_t key = (uint64_t(ins.ty) << 32) | uint64_t(ins.args[0]);
                auto& vec = seen_bc[key];
                ValueId dom_id = 0;
                for (const auto& [eb, eid] : vec) {
                    if (g.dominates(eb, b)) {
                        dom_id = eid;
                        break;
                    }
                }
                if (dom_id) {
                    if (rep.empty())
                        rep.assign(m.insts.size(), 0);
                    rep[id] = dom_id;
                    ins.flags |= IF_Dead;
                    any = true;
                } else {
                    vec.push_back({b, id});
                }
            }
        }
        if (any)
            apply_replacements(m, rep);
    }

    // 3d. Sweep dead Op::Bitcasts (use count == 0 after round-trip, retype, and CSE).
    {
        const size_t ni = m.insts.size();
        std::vector<uint32_t> ucnt(ni, 0);
        for (BlockId b : m.rpo) {
            const IrBlock& B = m.blocks[b];
            if (B.dead)
                continue;
            for (ValueId pid : B.phis) {
                if (m.insts[pid].flags & IF_Dead)
                    continue;
                for (size_t k = 0; k < m.insts[pid].extra.size(); k += 2)
                    if (m.insts[pid].extra[k] < ni)
                        ucnt[m.insts[pid].extra[k]]++;
            }
            for (ValueId id : B.body) {
                const IrInst& ins = m.insts[id];
                if (ins.flags & IF_Dead)
                    continue;
                for (int k = 0; k < 4; k++)
                    if (ins.args[k] && ins.args[k] < ni)
                        ucnt[ins.args[k]]++;
                for (ValueId v : ins.extra)
                    if (v && v < ni)
                        ucnt[v]++;
            }
            if (B.term) {
                const IrInst& tm = m.insts[B.term];
                for (int k = 0; k < 4; k++)
                    if (tm.args[k] && tm.args[k] < ni)
                        ucnt[tm.args[k]]++;
            }
        }
        for (const ShellReturnState& sr : m.shell_returns) {
            if (sr.exec < ni)
                ucnt[sr.exec]++;
            if (sr.scc < ni)
                ucnt[sr.scc]++;
            for (const auto& [r, v] : sr.regs)
                if (v < ni)
                    ucnt[v]++;
        }
        for (BlockId b : m.rpo) {
            if (m.blocks[b].dead)
                continue;
            for (ValueId id : m.blocks[b].body) {
                IrInst& ins = m.insts[id];
                if (!(ins.flags & IF_Dead) && ins.op == Op::Bitcast && ucnt[id] == 0)
                    ins.flags |= IF_Dead;
            }
        }
    }
}

} // namespace xlat::ir::exec_rbw_detail
