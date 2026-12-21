// Lockstep region lowering pass driver (pass_regions.h; design: native/areas/design/translator-regions.md).
#include "pass_regions.h"

#include "half_form.h"
#include "lane_active.h"
#include "lane_form.h"
#include "mem_slots.h"
#include "pass_regions_internal.h"
#include "shell_mesh.h"
#include "wave_mode.h"

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xlat::ir {

namespace {

using namespace regions_detail;

struct StageLaneForm final : LaneForm {
    mutable bool used_origins = false;
    explicit StageLaneForm(const IrModule& m) : LaneForm(m) {}
    uint8_t entry_class(const IrInst& i) const override {
        if (ir.stage == Stage::mesh) {
            switch (entry_kind(i.imm)) {
            case EntryKind::MeshGroupId:
                return C_U;
            case EntryKind::MeshStateReg:
                return C_W;
            default:
                break;
            }
        }
        return LaneForm::entry_class(i);
    }
    bool load_unchanged(ValueId load) const override {
        if (!load_reads_readonly_slot(ir, load))
            return false;
        if (ir.passes_run & Pass_Origins)
            used_origins = true;
        return true;
    }
};

// S-9 syntactic uniform-at-runtime guard check: true iff `v` depends only on group-uniform values,
// constants, pure ops, and `LdsRead`s whose address operand is group-uniform (transitively).
bool is_runtime_uniform_guard(const IrModule& m, const LaneForm& L, ValueId v) {
    std::vector<ValueId> stk{v};
    std::unordered_set<ValueId> vis{v};
    while (!stk.empty()) {
        const ValueId cur = stk.back();
        stk.pop_back();
        if (!cur || cur >= m.insts.size())
            continue;
        const IrInst& u = m.insts[cur];
        if (is_hoisted_val(u.op) && u.op != Op::Undef) {
            if (u.op == Op::Entry && L.entry_class(u) != LaneForm::C_U)
                return false;
            continue;
        }
        if (u.scope >= Scope::Workgroup || (cur < L.cls.size() && L.cls[cur] == LaneForm::C_U))
            continue;
        if (u.op == Op::LdsRead) {
            const ValueId addr = u.args[0];
            if (!addr ||
                (m.insts[addr].scope < Scope::Workgroup && !(addr < L.cls.size() && L.cls[addr] == LaneForm::C_U)))
                return false;
            continue;
        }
        if (u.op == Op::Phi) {
            // F-3: a Phi is runtime-uniform only if every incoming value is runtime-uniform AND every non-GU branch
            // controlling which predecessor reaches `u.block` is itself runtime-uniform.
            if (u.block >= L.sync.size())
                return false;
            if (L.sync[u.block] != LaneForm::C_U || L.floor[u.block] != LaneForm::C_U) {
                const BlockId pb = u.block;
                for (BlockId br_b : m.rpo) {
                    const IrBlock& BB = m.blocks[br_b];
                    if (BB.dead || !BB.term || m.insts[BB.term].op != Op::CondBranch || BB.succs.size() != 2)
                        continue;
                    const ValueId bcond = m.insts[BB.term].args[0];
                    if (bcond >= L.cls.size() || L.cls[bcond] == LaneForm::C_U || L.cls[bcond] == LaneForm::C_NONE)
                        continue;
                    const uint32_t J = br_b < L.ipdom.size() ? L.ipdom[br_b] : kNo;
                    bool controls_pb = (J == pb);
                    if (!controls_pb) {
                        uint8_t sides = 0;
                        bool is_loop = false;
                        for (int k = 0; k < 2; k++) {
                            for (BlockId x : L.region(BB.succs[k], J)) {
                                if (x == pb)
                                    sides |= uint8_t(1u << k);
                                if (x == br_b)
                                    is_loop = true;
                            }
                        }
                        if (sides == 3 || (is_loop && sides != 0))
                            controls_pb = true;
                    }
                    if (controls_pb && vis.insert(bcond).second)
                        stk.push_back(bcond);
                }
            }
            for (size_t k = 0; k + 1 < u.extra.size(); k += 2)
                if (u.extra[k] && vis.insert(u.extra[k]).second)
                    stk.push_back(u.extra[k]);
            continue;
        }
        if (u.op == Op::UboLoad || ((u.op == Op::SLoad || u.op == Op::SBufferLoad) && !(u.flags & (IF_Glc | IF_Dlc)))) {
            for (int k = 0; k < 4; k++)
                if (u.args[k] && vis.insert(u.args[k]).second)
                    stk.push_back(u.args[k]);
            for (ValueId a : u.extra)
                if (a && vis.insert(a).second)
                    stk.push_back(a);
            continue;
        }
        if (u.op == Op::MaskAny || u.op == Op::MaskFromLane || u.op == Op::MaskLaneBit || u.op == Op::ReadFirstLane ||
            u.op == Op::Copy || u.op == Op::Bitcast || u.op == Op::Extract || u.op == Op::LNot || u.op == Op::LAnd ||
            u.op == Op::LOr || u.op == Op::LXor || u.op == Op::Select || u.op == Op::LaneSelect || u.op == Op::Pack64 ||
            u.op == Op::Lo32 || u.op == Op::Hi32 || u.op == Op::MaskAnd || u.op == Op::MaskOr || u.op == Op::MaskXor ||
            u.op == Op::MaskAndN2 || u.op == Op::MaskNot || (u.op >= Op::IAdd && u.op <= Op::ICmp16) ||
            (u.op >= Op::FAdd && u.op <= Op::CvtPkU8F32)) {
            if (u.op == Op::LaneSelect) {
                if (!L.always_on(u.args[0])) {
                    if (!u.args[0] || !u.args[2] || m.insts[u.args[2]].op == Op::Undef)
                        return false;
                    if (vis.insert(u.args[0]).second)
                        stk.push_back(u.args[0]);
                    if (vis.insert(u.args[2]).second)
                        stk.push_back(u.args[2]);
                }
                if (u.args[1] && vis.insert(u.args[1]).second)
                    stk.push_back(u.args[1]);
                continue;
            }
            if (u.op == Op::ReadFirstLane) {
                if (vis.insert(u.args[0]).second)
                    stk.push_back(u.args[0]);
                continue;
            }
            for (int k = 0; k < 4; k++)
                if (u.args[k] && vis.insert(u.args[k]).second)
                    stk.push_back(u.args[k]);
            continue;
        }
        return false;
    }
    return true;
}

} // namespace

uint32_t wave_groups_of(const IrModule& ir, uint32_t subgroup_size) {
    if (ir.stage != Stage::compute || ir.compute_shell || ir.builder || ir.wave != 64 || subgroup_size >= 64 ||
        ir.uses_lds || ir.lds_bytes)
        return 1;
    const uint64_t thr = uint64_t(ir.group[0]) * ir.group[1] * ir.group[2];
    const uint64_t waves = (thr + 63) / 64;
    if (waves < 2 || waves > 16)
        return 1;
    // Blocks on a cycle of the main graph (Tarjan's strongly connected components); an outlined function's blocks
    // are dead in it and count as cyclic (they may be called from a loop).
    const uint32_t nb = uint32_t(ir.blocks.size());
    std::vector<uint8_t> cyclic(nb, 0);
    {
        std::vector<uint32_t> index(nb, ~0u), low(nb, 0), stack;
        std::vector<uint8_t> on(nb, 0);
        std::vector<std::pair<BlockId, uint32_t>> work; // (block, next successor)
        uint32_t next = 0;
        for (BlockId root = 0; root < nb; root++) {
            if (ir.blocks[root].dead || index[root] != ~0u)
                continue;
            work.push_back({root, 0});
            index[root] = low[root] = next++;
            stack.push_back(root), on[root] = 1;
            while (!work.empty()) {
                auto& [b, k] = work.back();
                const std::vector<BlockId>& su = ir.blocks[b].succs;
                if (k < su.size()) {
                    const BlockId s = su[k++];
                    if (s >= nb || ir.blocks[s].dead)
                        continue;
                    if (s == b)
                        cyclic[b] = 1;
                    if (index[s] == ~0u) {
                        index[s] = low[s] = next++;
                        stack.push_back(s), on[s] = 1;
                        work.push_back({s, 0});
                    } else if (on[s]) {
                        low[b] = std::min(low[b], index[s]);
                    }
                    continue;
                }
                const BlockId done = b;
                work.pop_back();
                if (!work.empty())
                    low[work.back().first] = std::min(low[work.back().first], low[done]);
                if (low[done] != index[done])
                    continue;
                std::vector<BlockId> comp;
                for (BlockId x = ~0u; x != done;) {
                    x = stack.back();
                    stack.pop_back(), on[x] = 0;
                    comp.push_back(x);
                }
                if (comp.size() > 1)
                    for (BlockId x : comp)
                        cyclic[x] = 1;
            }
        }
    }
    for (ValueId id = 1; id < ir.insts.size(); id++) {
        const IrInst& ins = ir.insts[id];
        if (ins.flags & IF_Dead)
            continue;
        if (ins.flags & (IF_LdsSyncSubgroup | IF_LdsSyncWorkgroup))
            return 1;
        const bool in_loop = ins.block >= nb || ir.blocks[ins.block].dead || cyclic[ins.block];
        switch (ins.op) {
        case Op::Barrier:
        case Op::WorkgroupAny:
        case Op::SendMsg:
        case Op::LdsRead:
        case Op::LdsWrite:
        case Op::LdsAtomic:
            return 1;
        case Op::BufAtomic:
        case Op::GlobalAtomic:
        case Op::ImgAtomic:
            if (in_loop && ins.ty != Ty::Void)
                return 1;
            break;
        case Op::SLoad:
        case Op::SBufferLoad:
        case Op::BufLoad:
        case Op::BufLoadFmt:
        case Op::GlobalLoad:
        case Op::ImgLoad:
            if (in_loop && (ins.flags & IF_Glc))
                return 1;
            break;
        default:
            break;
        }
    }
    return uint32_t(waves);
}

bool pass_regions(IrModule& m, Cfg& g, const PassOptions& opts, RegionStats* st_out) {
    RegionStats local;
    RegionStats& st = st_out ? *st_out : local;
    st = {};

    if (m.stage != Stage::compute && m.stage != Stage::mesh)
        return true;
    if (!(m.passes_run & Pass_Uniformity))
        return true;
    if (m.uses_lds && !(m.passes_run & Pass_Lds))
        return true;

    const uint32_t sg = opts.target_subgroup_size ? opts.target_subgroup_size : 32u;
    // Decided once, before any region: a region lowered for a one-wave host workgroup may add a WorkgroupAny (a vote
    // over that one wave), which wave_groups_of would read as joining waves.
    if (m.wave_groups <= 1)
        m.wave_groups = wave_groups_of(m, sg);
    const bool multi_wave = (m.stage == Stage::mesh) || (!m.compute_shell && !is_single_wave_compute(m));
    const bool halves = (m.wave == 64 && sg < 64);
    if (!multi_wave && !halves)
        return true;

    bool mesh_sendmsg_ok = false;
    auto collect_seeds = [&](StageLaneForm& L_out, bool use_half_mode,
                             std::vector<ValueId>& dropped_bars) -> std::vector<HalfSeed> {
        dropped_bars.clear();
        if (m.stage == Stage::mesh) {
            EmitOptions eo;
            eo.target_subgroup_size = sg;
            const MeshFacts mf = mesh_facts(m, eo);
            dropped_bars = mf.dropped_barriers;
            mesh_sendmsg_ok = mf.sendmsg_ok;
            if (mf.decision.ok)
                return {};
        }
        L_out.half_mode = use_half_mode;
        active_lane_pairs_into(L_out);
        drop_active_lane_reads(L_out);

        auto apart = [&](BlockId b) { return half_apart(L_out, b); };
        auto non_wu = [&](BlockId b) { return b < L_out.non_wu.size() && L_out.non_wu[b] != 0; };
        auto is_sg_only_barrier = [&](const IrInst& u) {
            if (halves)
                return false;
            if (u.op == Op::Barrier)
                return u.sub == Barrier_Subgroup;
            return (u.flags & IF_LdsSyncSubgroup) != 0 && (u.flags & IF_LdsSyncWorkgroup) == 0;
        };
        bool any_non_gu_bar = false;
        std::unordered_set<ValueId> drop_set(dropped_bars.begin(), dropped_bars.end());
        const bool mesh_drops = m.stage == Stage::mesh && !L_out.lds && !L_out.stores;
        L_out.each_live([&](ValueId id) {
            const IrInst& u = m.insts[id];
            if (!apart(u.block))
                return;
            // When the console wave fits in one host subgroup (!halves), a subgroup-only barrier /
            // IF_LdsSyncSubgroup lowers to OpControlBarrier(ScopeSubgroup) and only requires wave
            // uniformity (!non_wu), not workgroup uniformity (spv_lds_io.cpp, pass_lockstep.cpp).
            if (is_sg_only_barrier(u) && !non_wu(u.block))
                return;
            if (u.op == Op::Barrier && !drop_set.count(id) && !mesh_drops)
                any_non_gu_bar = true;
            if (u.flags & (IF_LdsSyncSubgroup | IF_LdsSyncWorkgroup))
                any_non_gu_bar = true;
        });

        if (!use_half_mode && L_out.failures.empty() && !any_non_gu_bar)
            return {};

        if (halves) {
            std::vector<ValueId> hl;
            ValueId at = 0;
            uint32_t eo_n = 0;
            if (half_form(L_out, hl, at, &eo_n).empty() && !any_non_gu_bar)
                return {};
            if (m.stage == Stage::compute && !use_half_mode && !any_non_gu_bar) {
                // S-4: wave_mode_compute also accepts half_mode=true directly without region lowering (mesh_facts runs
                // its own half_mode retry in collect_seeds above).
                StageLaneForm H(m);
                H.half_mode = true;
                active_lane_pairs_into(H);
                drop_active_lane_reads(H);
                std::vector<ValueId> h_hl;
                ValueId h_at = 0;
                uint32_t h_eo = 0;
                if (half_form(H, h_hl, h_at, &h_eo).empty())
                    return {};
            }
        } else if (!any_non_gu_bar) {
            return {};
        }

        std::vector<HalfSeed> seeds = half_form_unshown(L_out, dropped_bars);
        if (!halves) {
            seeds.erase(std::remove_if(seeds.begin(), seeds.end(),
                                       [&](const HalfSeed& s) {
                                           if (!s.is_barrier)
                                               return true;
                                           if (s.at && s.at < m.insts.size() && is_sg_only_barrier(m.insts[s.at]) &&
                                               !non_wu(s.in))
                                               return true;
                                           return false;
                                       }),
                        seeds.end());
        }
        return seeds;
    };

    auto refuse = [&](uint32_t pc, const std::string& detail) -> bool {
        st.refusal = detail;
        m.pass_refusal = {Reason::unsupported_construct, pc, "pass_regions", detail};
        return false;
    };

    auto clear_stale_lockstep = [&]() {
        // S-3: pass_regions has verified 1-lane / half_form (every remaining non-GU op is half_local and zero non-GU
        // barriers remain); clear pass_lockstep's conservative K-6 region markers so spv_wave.cpp does not false-refuse
        // GU exchanges inside half-local SkipPiece envelopes (while spv_wave's !group_uniform guard still enforces
        // every real v_xchg barrier).
        m.regions.clear();
        m.lockstep_non_gu_xchg_blocks.clear();
        m.lockstep_region_reason.clear();
    };

    auto finish_no_seeds = [&](StageLaneForm& L_fin, bool use_hm) -> bool {
        clear_stale_lockstep();
        if (halves) {
            EmitOptions eo;
            eo.target_subgroup_size = sg;
            WaveModeDecision wd;
            if (m.stage == Stage::mesh) {
                wd = mesh_facts(m, eo).decision;
            } else {
                wd = m.compute_shell ? choose_wave_mode_compute_test(m, eo) : choose_wave_mode_compute(m, eo);
            }
            if (wd.ok && wd.mode == WaveMode::WorkgroupLockstep) {
                if (L_fin.cls.empty()) {
                    L_fin.half_mode = use_hm;
                    L_fin.uniform_on = active_lane_pairs(m, nullptr, use_hm);
                    L_fin.run_form();
                    drop_active_lane_reads(L_fin);
                }
                if (guard_empty_half_regions(m, g, L_fin, wd.half_local, st)) {
                    refresh_cfg_and_ir(m, g);
                    pass_uniformity(m, g, opts);
                    std::string verr;
                    if (!verify_ir(m, g, verr))
                        return refuse(0, "IR verification failed after empty-half skip: " + verr);
                }
            }
        }
        return true;
    };

    // Bounded fixpoint loop (up to 16 rounds).
    for (int round = 0; round < 16; round++) {
        const bool use_half_mode = (round > 0);
        std::vector<ValueId> dropped_bars;
        std::unique_ptr<StageLaneForm> Lp = std::make_unique<StageLaneForm>(m);
        std::vector<HalfSeed> seeds = collect_seeds(*Lp, use_half_mode, dropped_bars);
        if (seeds.empty())
            return finish_no_seeds(*Lp, use_half_mode);

        // Step 2: Unified epilogue Return (round 0 only, when !compute_shell && shell_returns.empty() && >=2 Returns).
        if (round == 0 && !m.compute_shell && m.shell_returns.empty()) {
            std::vector<BlockId> ret_blks;
            for (BlockId b : m.rpo)
                if (!m.blocks[b].dead && m.blocks[b].term && m.insts[m.blocks[b].term].op == Op::Return)
                    ret_blks.push_back(b);
            if (ret_blks.size() >= 2) {
                const BlockId ep = new_block(m);
                const uint32_t ep_pc = m.insts[m.blocks[ret_blks[0]].term].orig_pc;
                emit_op(m, ep, Op::Return, Ty::Void, {}, 0, ep_pc);
                for (BlockId rb : ret_blks)
                    set_branch(m, rb, ep, m.insts[m.blocks[rb].term].orig_pc);
                st.unified_returns = uint32_t(ret_blks.size());
                refresh_cfg_and_ir(m, g);
                pass_uniformity(m, g, opts);
                Lp = std::make_unique<StageLaneForm>(m);
                seeds = collect_seeds(*Lp, false, dropped_bars);
                if (seeds.empty())
                    return finish_no_seeds(*Lp, false);
            }
        }
        StageLaneForm& L = *Lp;

        // Step 3 (S-7): Find minimal GU SESE regions [E, X) enclosing every seed, merging overlaps.
        const uint32_t nb0 = uint32_t(m.blocks.size());
        const std::vector<uint32_t> ipdom = compute_ipdom(m);
        auto is_gu = [&](BlockId b) { return b < nb0 && !half_apart(L, b); };

        struct Region {
            BlockId E = 0, X = 0;
            std::unordered_set<BlockId> blocks;
            std::vector<HalfSeed> seeds;
        };

        // Incrementally expand reachable blocks from `E` without crossing `X` using a flat visited bitset.
        // If `[E, X)` has a side entry `p` (a block `b` not dominated by `E`, or `b != E` with a live pred `p`
        // outside `[E, X)`), widen `E` up its GU dominator chain (when `!g.dominates(E, side)`) or advance `X`
        // down `ipdom` (when `g.dominates(E, side)`) until `[E, X)` is a valid single-entry GU SESE region.
        std::vector<uint32_t> vis_gen(nb0, 0);
        uint32_t cur_gen = 0;
        auto find_gu_region = [&](BlockId& E, const std::vector<HalfSeed>& req_seeds, uint32_t& X_out,
                                  std::unordered_set<BlockId>& rblks_out) -> bool {
            for (;;) {
                uint32_t X = ipdom[E];
                if (X >= nb0)
                    return false;
                ++cur_gen;
                std::vector<BlockId> collected;
                std::vector<BlockId> wl;
                auto expand_until = [&](BlockId stop) {
                    while (!wl.empty()) {
                        const BlockId u = wl.back();
                        wl.pop_back();
                        if (u == stop || u >= nb0 || vis_gen[u] == cur_gen)
                            continue;
                        vis_gen[u] = cur_gen;
                        collected.push_back(u);
                        for (BlockId s : m.blocks[u].succs)
                            if (s != stop && s < nb0 && !m.blocks[s].dead && vis_gen[s] != cur_gen)
                                wl.push_back(s);
                    }
                };
                wl.push_back(E);
                uint32_t prev_stop = kNo;
                bool widen_e = false;
                BlockId side_blk = kNo;
                while (X < nb0) {
                    if (prev_stop != kNo && prev_stop < nb0 && !m.blocks[prev_stop].dead &&
                        vis_gen[prev_stop] != cur_gen)
                        wl.push_back(BlockId(prev_stop));
                    expand_until(BlockId(X));
                    prev_stop = X;
                    if (is_gu(BlockId(X))) {
                        bool all_in = true;
                        for (const HalfSeed& s : req_seeds) {
                            if (s.in >= nb0 || vis_gen[s.in] != cur_gen) {
                                all_in = false;
                                break;
                            }
                        }
                        if (all_in) {
                            side_blk = kNo;
                            for (BlockId b : collected) {
                                if (!g.dominates(E, b)) {
                                    side_blk = b;
                                    break;
                                }
                                if (b != E) {
                                    for (BlockId p : m.blocks[b].preds) {
                                        if (p < nb0 && !m.blocks[p].dead && vis_gen[p] != cur_gen) {
                                            side_blk = p;
                                            break;
                                        }
                                    }
                                    if (side_blk != kNo)
                                        break;
                                }
                            }
                            if (side_blk == kNo) {
                                X_out = X;
                                rblks_out.clear();
                                for (BlockId b : collected)
                                    rblks_out.insert(b);
                                return true;
                            }
                            if (!g.dominates(E, side_blk)) {
                                widen_e = true;
                                break;
                            }
                        }
                    }
                    if (ipdom[X] == X)
                        break;
                    X = ipdom[X];
                }
                if (!widen_e)
                    return false;
                BlockId new_E = E;
                while (new_E != 0 && !g.dominates(new_E, side_blk)) {
                    const uint32_t d = g.blocks[new_E].idom;
                    if (d == kNo || d == new_E) {
                        new_E = 0;
                        break;
                    }
                    new_E = d;
                }
                while (new_E != 0 && !is_gu(new_E)) {
                    const uint32_t d = g.blocks[new_E].idom;
                    if (d == kNo || d == new_E) {
                        new_E = 0;
                        break;
                    }
                    new_E = d;
                }
                if (new_E == E)
                    return false;
                E = new_E;
            }
        };

        // Group seeds that share the same lowest GU dominator `E` before building regions: all seeds with the same `E`
        // necessarily overlap (all contain `E`), so building once per distinct `E` avoids O(|seeds|^2 * |R|) work.
        std::vector<BlockId> e_order;
        std::unordered_map<BlockId, std::vector<HalfSeed>> seeds_by_e;
        for (const HalfSeed& sd : seeds) {
            BlockId E = sd.in;
            while (E < nb0 && !is_gu(E)) {
                const uint32_t d = g.blocks[E].idom;
                if (d == kNo || d == E)
                    break;
                E = d;
            }
            if (!is_gu(E))
                E = 0;
            auto& bucket = seeds_by_e[E];
            if (bucket.empty())
                e_order.push_back(E);
            bucket.push_back(sd);
        }

        std::vector<Region> regs;
        regs.reserve(e_order.size());
        for (BlockId E : e_order) {
            auto& bucket = seeds_by_e[E];
            uint32_t X = nb0;
            std::unordered_set<BlockId> rblks;
            if (!find_gu_region(E, bucket, X, rblks))
                return refuse(m.insts[bucket[0].at].orig_pc,
                              "lockstep region has no group-uniform post-dominator enclosing seed");
            regs.push_back({E, BlockId(X), std::move(rblks), std::move(bucket)});
        }

        // Merge overlapping regions until disjoint.
        for (bool merged = true; merged;) {
            merged = false;
            for (size_t i = 0; i < regs.size() && !merged; i++) {
                for (size_t j = i + 1; j < regs.size() && !merged; j++) {
                    bool ov = false;
                    const auto& small =
                        regs[i].blocks.size() <= regs[j].blocks.size() ? regs[i].blocks : regs[j].blocks;
                    const auto& large =
                        regs[i].blocks.size() <= regs[j].blocks.size() ? regs[j].blocks : regs[i].blocks;
                    for (BlockId b : small)
                        if (large.count(b)) {
                            ov = true;
                            break;
                        }
                    if (!ov)
                        continue;
                    BlockId E = regs[i].E;
                    while (!g.dominates(E, regs[j].E)) {
                        const uint32_t d = g.blocks[E].idom;
                        if (d == kNo || d == E) {
                            E = 0;
                            break;
                        }
                        E = d;
                    }
                    while (E > 0 && !is_gu(E)) {
                        const uint32_t d = g.blocks[E].idom;
                        if (d == kNo || d == E) {
                            E = 0;
                            break;
                        }
                        E = d;
                    }
                    regs[i].seeds.insert(regs[i].seeds.end(), regs[j].seeds.begin(), regs[j].seeds.end());
                    uint32_t X = nb0;
                    std::unordered_set<BlockId> rblks;
                    if (!find_gu_region(E, regs[i].seeds, X, rblks))
                        return refuse(0, "merged lockstep regions have no group-uniform post-dominator");
                    regs[i].E = E;
                    regs[i].X = BlockId(X);
                    regs[i].blocks = std::move(rblks);
                    regs.erase(regs.begin() + ptrdiff_t(j));
                    merged = true;
                }
            }
        }

        // Step 4: Check all preconditions on every region (R-4, R-10, S-9) BEFORE mutating IR.
        std::unordered_set<ValueId> drop_set(dropped_bars.begin(), dropped_bars.end());
        const bool mesh_drops = m.stage == Stage::mesh && !L.lds && !L.stores;
        for (const Region& R : regs) {
            for (BlockId b : R.blocks) {
                if (!g.dominates(R.E, b))
                    return refuse(0, "lockstep region is not single-entry (entry does not dominate region block)");
                if (b != R.E) {
                    for (BlockId p : m.blocks[b].preds)
                        if (!R.blocks.count(p))
                            return refuse(0, "lockstep region has a side entry");
                }
                for (BlockId s : m.blocks[b].succs) {
                    if (R.blocks.count(s) && g.blocks[s].rpo <= g.blocks[b].rpo && !g.dominates(s, b))
                        return refuse(0, "lockstep region contains an irreducible cycle");
                }
            }
            std::vector<BlockId> bar_blks;
            for (BlockId b : R.blocks) {
                for (ValueId id : m.blocks[b].body) {
                    const IrInst& u = m.insts[id];
                    if (u.flags & IF_Dead)
                        continue;
                    if (u.op == Op::SendMsg) {
                        const bool proven_mesh_alloc =
                            m.stage == Stage::mesh && (u.imm & 0xfu) == 9u && mesh_sendmsg_ok;
                        if (!proven_mesh_alloc)
                            return refuse(u.orig_pc,
                                          "lockstep region contains Op::SendMsg (wave-divergent allocation)");
                    }
                    if (u.op == Op::Barrier && !drop_set.count(id) && !mesh_drops)
                        bar_blks.push_back(b);
                }
            }
            if (!bar_blks.empty()) {
                std::vector<uint8_t> is_bar_blk(nb0, 0);
                std::vector<BlockId> rev_wl;
                std::vector<uint8_t> can_reach_bar(nb0, 0);
                for (BlockId b : m.rpo)
                    for (ValueId id : m.blocks[b].body)
                        if (!(m.insts[id].flags & IF_Dead) && m.insts[id].op == Op::Barrier && !drop_set.count(id) &&
                            !mesh_drops) {
                            if (!is_bar_blk[b]) {
                                is_bar_blk[b] = 1;
                                can_reach_bar[b] = 1;
                                rev_wl.push_back(b);
                            }
                        }
                while (!rev_wl.empty()) {
                    const BlockId u = rev_wl.back();
                    rev_wl.pop_back();
                    for (BlockId p : m.blocks[u].preds) {
                        if (p < nb0 && !m.blocks[p].dead && !can_reach_bar[p]) {
                            can_reach_bar[p] = 1;
                            rev_wl.push_back(p);
                        }
                    }
                }

                std::vector<BlockId> bar_wl;
                auto reaches_bar_excluding = [&](BlockId start, BlockId excl_bar) -> bool {
                    if (start >= nb0 || !can_reach_bar[start] || start == excl_bar)
                        return false;
                    ++cur_gen;
                    bar_wl.clear();
                    bar_wl.push_back(start);
                    while (!bar_wl.empty()) {
                        const BlockId u = bar_wl.back();
                        bar_wl.pop_back();
                        if (u == excl_bar || vis_gen[u] == cur_gen)
                            continue;
                        vis_gen[u] = cur_gen;
                        if (is_bar_blk[u])
                            return true;
                        for (BlockId s : m.blocks[u].succs)
                            if (s < nb0 && !m.blocks[s].dead && can_reach_bar[s] && vis_gen[s] != cur_gen)
                                bar_wl.push_back(s);
                    }
                    return false;
                };

                for (BlockId b : R.blocks) {
                    const ValueId tid = m.blocks[b].term;
                    if (!tid || m.insts[tid].op != Op::CondBranch || m.blocks[b].succs.size() != 2)
                        continue;
                    const ValueId cond = m.insts[tid].args[0];
                    if (cond < L.cls.size() && L.cls[cond] == LaneForm::C_U)
                        continue;
                    const uint32_t J = ipdom[b];
                    const BlockId s0 = m.blocks[b].succs[0], s1 = m.blocks[b].succs[1];
                    auto arm_bar = [&](BlockId s) -> BlockId {
                        if (s >= nb0 || !can_reach_bar[s])
                            return kNo;
                        ++cur_gen;
                        bar_wl.clear();
                        bar_wl.push_back(s);
                        while (!bar_wl.empty()) {
                            const BlockId u = bar_wl.back();
                            bar_wl.pop_back();
                            if (u == J || vis_gen[u] == cur_gen)
                                continue;
                            vis_gen[u] = cur_gen;
                            if (is_bar_blk[u])
                                return u;
                            for (BlockId nx : m.blocks[u].succs)
                                if (nx < nb0 && !m.blocks[nx].dead && can_reach_bar[nx] && vis_gen[nx] != cur_gen)
                                    bar_wl.push_back(nx);
                        }
                        return kNo;
                    };
                    const BlockId b0 = arm_bar(s0), b1 = arm_bar(s1);
                    bool count_differs = false;
                    if (b0 != kNo && reaches_bar_excluding(s1, b0))
                        count_differs = true;
                    if (b1 != kNo && reaches_bar_excluding(s0, b1))
                        count_differs = true;
                    if (count_differs) {
                        if (!is_runtime_uniform_guard(m, L, cond))
                            return refuse(
                                m.insts[tid].orig_pc,
                                "divergent barriers in lockstep region without uniform-at-runtime guard (R-10)");
                    }
                }
            }
        }

        // Build global set of seed ValueIds.
        // For LaneForm's "vote read as a value" failures, `s.at` is the reader (e.g. Select, MaskSelect, LNot, Phi,
        // LAnd/LOr/LXor/Copy) rather than the underlying MaskAny: unwrap every operand to seed the MaskAny itself,
        // and mark pure vote readers so they are split into GU SeedBlocks alongside their MaskAny (keeping both
        // `!non_gu[vote]` and `!non_gu[reader]` satisfied in half_form without wrapping the reader in a SkipPiece).
        auto is_pure_vote_reader = [](Op op) {
            switch (op) {
            case Op::Select:
            case Op::MaskSelect:
            case Op::LNot:
            case Op::LAnd:
            case Op::LOr:
            case Op::LXor:
            case Op::Copy:
                return true;
            default:
                return false;
            }
        };
        std::unordered_set<ValueId> seed_vals;
        std::unordered_set<ValueId> pure_vote_seeds;
        auto unwrap_vote_operand = [&](ValueId a, ValueId reader_id) {
            ValueId chain[8];
            int nchain = 0;
            ValueId cur = a;
            for (int d = 0; d < 8 && cur && cur < m.insts.size(); d++) {
                const IrInst& ci = m.insts[cur];
                if (ci.op == Op::MaskAny) {
                    seed_vals.insert(cur);
                    for (int k = 0; k < nchain; k++)
                        pure_vote_seeds.insert(chain[k]);
                    if (is_pure_vote_reader(m.insts[reader_id].op))
                        pure_vote_seeds.insert(reader_id);
                    return;
                }
                if (ci.op == Op::LNot || ci.op == Op::Copy) {
                    chain[nchain++] = cur;
                    cur = ci.args[0];
                    continue;
                }
                break;
            }
        };
        for (const Region& R : regs)
            for (const HalfSeed& s : R.seeds) {
                seed_vals.insert(s.at);
                if (s.at && s.at < m.insts.size() && s.why.find("read as a value") != std::string::npos) {
                    const IrInst& su = m.insts[s.at];
                    if (su.op == Op::Phi) {
                        for (size_t k = 0; k + 1 < su.extra.size(); k += 2)
                            unwrap_vote_operand(su.extra[k], s.at);
                    } else {
                        for (int k = 0; k < 4; k++)
                            if (su.args[k])
                                unwrap_vote_operand(su.args[k], s.at);
                        for (ValueId a : su.extra)
                            if (a)
                                unwrap_vote_operand(a, s.at);
                    }
                }
            }

        // Step 5-8: Lower each disjoint region [E, X).
        for (Region& R : regs) {
            st.regions_lowered++;
            st.seeds_lowered += uint32_t(R.seeds.size());

            // Step 5 (S-8): Hoist pure group-uniform slice to E (never speculate unchecked direct-BDA loads).
            {
                std::unordered_set<BlockId> pdom_of_E;
                for (uint32_t x = R.E; x < nb0 && pdom_of_E.insert(BlockId(x)).second;) {
                    if (ipdom[x] == x || ipdom[x] >= nb0)
                        break;
                    x = ipdom[x];
                }
                auto safe_to_hoist_from = [&](ValueId id, BlockId b) -> bool {
                    const IrInst& u = m.insts[id];
                    if (pdom_of_E.count(b))
                        return true;
                    if (u.op == Op::SLoad) {
                        auto it = m.mem_origins.find(id);
                        if (it != m.mem_origins.end() && it->second.kind == 5)
                            return false;
                    }
                    if (u.op == Op::SBufferLoad && (u.flags & IF_RangeDirect))
                        return false;
                    return true;
                };
                std::unordered_set<ValueId> hoisted_ok;
                auto defined_at_or_above_E = [&](ValueId v) -> bool {
                    if (!v || v >= m.insts.size())
                        return true;
                    const IrInst& d = m.insts[v];
                    if (is_hoisted_val(d.op))
                        return true;
                    if (d.block == R.E || !R.blocks.count(d.block))
                        return true;
                    return hoisted_ok.count(v) != 0;
                };
                std::vector<BlockId> rpo_r;
                for (BlockId b : m.rpo)
                    if (b != R.E && R.blocks.count(b))
                        rpo_r.push_back(b);
                for (bool moved = true; moved;) {
                    moved = false;
                    for (BlockId b : rpo_r) {
                        std::vector<ValueId> kept;
                        kept.reserve(m.blocks[b].body.size());
                        for (ValueId id : m.blocks[b].body) {
                            IrInst& u = m.insts[id];
                            if ((u.flags & IF_Dead) || !is_pure_gu_slice_op(u) || !safe_to_hoist_from(id, b) ||
                                seed_vals.count(id)) {
                                kept.push_back(id);
                                continue;
                            }
                            bool ops_ok = true;
                            for (int k = 0; k < 4; k++)
                                if (u.args[k] && !defined_at_or_above_E(u.args[k]))
                                    ops_ok = false;
                            for (ValueId a : u.extra)
                                if (a && !defined_at_or_above_E(a))
                                    ops_ok = false;
                            const bool is_gu_val =
                                (u.scope >= Scope::Workgroup) || (id < L.cls.size() && L.cls[id] == LaneForm::C_U);
                            if (ops_ok && is_gu_val) {
                                u.block = R.E;
                                m.blocks[R.E].body.push_back(id);
                                hoisted_ok.insert(id);
                                st.gu_slices_hoisted++;
                                moved = true;
                            } else {
                                kept.push_back(id);
                            }
                        }
                        m.blocks[b].body.swap(kept);
                    }
                }
            }

            // Step 6 (S-2): Split blocks at seeds inside R.blocks.
            std::unordered_set<BlockId> body_seed_blks, ctrl_seed_blks;
            std::unordered_map<BlockId, BlockId> split_tail;
            split_blocks_at_seeds(m, R.blocks, seed_vals, body_seed_blks, split_tail);
            // Also split pure vote readers (e.g. Select/MaskSelect/LNot reading a MaskAny vote) into GU SeedBlocks
            // so lower_single_block does not wrap them in a non-GU SkipPiece.
            if (!pure_vote_seeds.empty()) {
                std::vector<BlockId> work(R.blocks.begin(), R.blocks.end());
                for (BlockId b : work) {
                    if (m.blocks[b].dead || body_seed_blks.count(b))
                        continue;
                    bool has_pv = false, has_other = false;
                    for (ValueId id : m.blocks[b].body) {
                        if (m.insts[id].flags & IF_Dead)
                            continue;
                        if (pure_vote_seeds.count(id))
                            has_pv = true;
                        else
                            has_other = true;
                    }
                    if (!has_pv)
                        continue;
                    if (!has_other) {
                        body_seed_blks.insert(b);
                        continue;
                    }
                    struct Run {
                        bool is_pv;
                        std::vector<ValueId> ops;
                    };
                    std::vector<Run> runs;
                    for (ValueId id : m.blocks[b].body) {
                        if (m.insts[id].flags & IF_Dead)
                            continue;
                        const bool pv = pure_vote_seeds.count(id) != 0;
                        if (runs.empty() || runs.back().is_pv != pv)
                            runs.push_back({pv, {}});
                        runs.back().ops.push_back(id);
                    }
                    if (runs.size() <= 1) {
                        if (!runs.empty() && runs[0].is_pv)
                            body_seed_blks.insert(b);
                        continue;
                    }
                    const ValueId orig_term = m.blocks[b].term;
                    const std::vector<BlockId> orig_succs = m.blocks[b].succs;
                    const uint32_t orig_pc = orig_term ? m.insts[orig_term].orig_pc : 0;
                    std::vector<BlockId> chain{b};
                    for (size_t k = 1; k < runs.size(); k++) {
                        const BlockId nb_id = new_block(m);
                        R.blocks.insert(nb_id);
                        chain.push_back(nb_id);
                    }
                    const BlockId last_b = chain.back();
                    for (auto& kv : split_tail)
                        if (kv.second == b)
                            kv.second = last_b;
                    split_tail[b] = last_b;
                    for (size_t k = 0; k < runs.size(); k++) {
                        const BlockId cur = chain[k];
                        m.blocks[cur].body = std::move(runs[k].ops);
                        for (ValueId id : m.blocks[cur].body)
                            m.insts[id].block = cur;
                        if (runs[k].is_pv)
                            body_seed_blks.insert(cur);
                        if (k + 1 < runs.size()) {
                            m.blocks[cur].term = 0;
                            set_branch(m, cur, chain[k + 1], orig_pc);
                        } else {
                            m.blocks[cur].term = orig_term;
                            if (orig_term)
                                m.insts[orig_term].block = cur;
                            m.blocks[cur].succs = orig_succs;
                        }
                    }
                    for (BlockId s : orig_succs) {
                        if (m.blocks[s].dead)
                            continue;
                        for (ValueId pid : m.blocks[s].phis) {
                            if (m.insts[pid].flags & IF_Dead)
                                continue;
                            auto& ex = m.insts[pid].extra;
                            for (size_t k = 0; k + 1 < ex.size(); k += 2)
                                if (BlockId(ex[k + 1]) == b)
                                    ex[k + 1] = last_b;
                        }
                    }
                    for (ShellReturnState& sr : m.shell_returns)
                        if (sr.block == b)
                            sr.block = last_b;
                }
            }
            for (const HalfSeed& sd : R.seeds) {
                if (!is_body_seed(m, sd.at, seed_vals) && !pure_vote_seeds.count(sd.at)) {
                    BlockId sb = sd.in;
                    if (auto it = split_tail.find(sb); it != split_tail.end())
                        sb = it->second;
                    if (R.blocks.count(sb))
                        ctrl_seed_blks.insert(sb);
                }
            }

            refresh_cfg_and_ir(m, g);

            // Step 8: Recursively lower [E, X) with a scoped monotone use-list index.
            ScopedUseIndex use_guard(m);
            const ValueId true_E = emit_const_bool(m, true);
            LowerResult res;
            std::unordered_map<ValueId, ValueId> remapped;
            if (!lower_subcfg(m, g, L, R.E, R.X, R.blocks, body_seed_blks, ctrl_seed_blks, true_E, kNo, st, res,
                              remapped, nullptr))
                return refuse(0, st.refusal.empty() ? "lockstep region lowering failed" : st.refusal);

            // Connect res.last_blk -> R.X and apply S-1 Select merges to R.X's Phis fed from R.blocks.
            const uint32_t x_pc = m.blocks[R.X].term ? m.insts[m.blocks[R.X].term].orig_pc : 0;
            if (!m.blocks[R.X].phis.empty()) {
                bool has_ext_pred = false;
                for (BlockId p : m.blocks[R.X].preds)
                    if (!R.blocks.count(p) && p != res.last_blk)
                        has_ext_pred = true;

                std::unordered_map<ValueId, ValueId> phi_repl;
                std::unordered_set<ValueId> phi_skip;
                for (ValueId pid : m.blocks[R.X].phis) {
                    if (m.insts[pid].flags & IF_Dead)
                        continue;
                    const Ty ph_ty = m.insts[pid].ty;
                    const uint32_t ph_pc = m.insts[pid].orig_pc;
                    const std::vector<ValueId> ph_extra = m.insts[pid].extra;
                    std::vector<std::pair<ValueId, ValueId>> in_terms;
                    std::vector<ValueId> ext_extra;
                    for (size_t k = 0; k + 1 < ph_extra.size(); k += 2) {
                        const ValueId val = ph_extra[k];
                        const BlockId pr = BlockId(ph_extra[k + 1]);
                        auto it = res.edge_to_X.find(pr);
                        if (it != res.edge_to_X.end()) {
                            in_terms.push_back({val, it->second});
                        } else if (!R.blocks.count(pr)) {
                            ext_extra.push_back(val);
                            ext_extra.push_back(pr);
                        }
                    }
                    if (in_terms.empty())
                        continue;
                    ValueId merged = in_terms[0].first;
                    for (size_t k = 1; k < in_terms.size(); k++)
                        merged =
                            emit_select(m, res.last_blk, ph_ty, in_terms[k].second, in_terms[k].first, merged, ph_pc);
                    if (!has_ext_pred && ext_extra.empty()) {
                        m.insts[pid].flags |= IF_Dead;
                        phi_repl[pid] = merged;
                        phi_skip.insert(merged);
                    } else {
                        ext_extra.push_back(merged);
                        ext_extra.push_back(res.last_blk);
                        m.insts[pid].extra.swap(ext_extra);
                        use_index_record(m, pid);
                    }
                }
                if (!phi_repl.empty()) {
                    const std::unordered_set<BlockId> none;
                    replace_uses_outside_map(m, none, phi_repl, phi_skip);
                }
                if (!has_ext_pred) {
                    auto& phis = m.blocks[R.X].phis;
                    phis.erase(std::remove_if(phis.begin(), phis.end(),
                                              [&](ValueId id) { return (m.insts[id].flags & IF_Dead) != 0; }),
                               phis.end());
                }
            }
            set_branch(m, res.last_blk, R.X, x_pc);
        }

        // Step 9 (S-3, S-11): Refresh Cfg, m.rpo, preds, run pure DCE, re-run pass_uniformity, and verify_ir.
        refresh_cfg_and_ir(m, g);
        {
            std::vector<uint8_t> live_v(m.insts.size(), 0);
            std::vector<ValueId> wl;
            auto mark_v = [&](ValueId v) {
                if (v && v < m.insts.size() && !(m.insts[v].flags & IF_Dead) && !live_v[v]) {
                    live_v[v] = 1;
                    wl.push_back(v);
                }
            };
            auto is_dce_eligible = [](const IrInst& u) {
                if (u.flags & (IF_LdsSyncSubgroup | IF_LdsSyncWorkgroup))
                    return false;
                switch (u.op) {
                case Op::ReadFirstLane:
                case Op::MaskAny:
                case Op::MaskFromLane:
                case Op::Phi:
                case Op::Select:
                case Op::MaskSelect:
                case Op::LAnd:
                case Op::LOr:
                case Op::LNot:
                case Op::Copy:
                    return true;
                default:
                    return false;
                }
            };
            for (BlockId b : m.rpo) {
                if (m.blocks[b].dead)
                    continue;
                for (ValueId id : m.blocks[b].body)
                    if (!(m.insts[id].flags & IF_Dead) && !is_dce_eligible(m.insts[id]))
                        mark_v(id);
                if (m.blocks[b].term)
                    mark_v(m.blocks[b].term);
            }
            for (const ShellReturnState& sr : m.shell_returns) {
                mark_v(sr.exec);
                mark_v(sr.scc);
                for (const auto& [r, v] : sr.regs)
                    mark_v(v);
            }
            while (!wl.empty()) {
                const ValueId v = wl.back();
                wl.pop_back();
                const IrInst& u = m.insts[v];
                if (u.op == Op::Phi) {
                    for (size_t k = 0; k + 1 < u.extra.size(); k += 2)
                        mark_v(u.extra[k]);
                } else {
                    for (int k = 0; k < 4; k++)
                        mark_v(u.args[k]);
                    for (ValueId a : u.extra)
                        mark_v(a);
                }
            }
            for (BlockId b : m.rpo) {
                if (m.blocks[b].dead)
                    continue;
                auto& phis = m.blocks[b].phis;
                phis.erase(std::remove_if(phis.begin(), phis.end(),
                                          [&](ValueId id) {
                                              if (!live_v[id]) {
                                                  m.insts[id].flags |= IF_Dead;
                                                  return true;
                                              }
                                              return false;
                                          }),
                           phis.end());
                auto& body = m.blocks[b].body;
                body.erase(std::remove_if(body.begin(), body.end(),
                                          [&](ValueId id) {
                                              if (!live_v[id]) {
                                                  m.insts[id].flags |= IF_Dead;
                                                  return true;
                                              }
                                              return false;
                                          }),
                           body.end());
            }
        }
        pass_uniformity(m, g, opts);

        std::string verr;
        if (!verify_ir(m, g, verr))
            return refuse(0, "IR verification failed after pass_regions: " + verr);
    }
    return refuse(0, "lockstep region lowering did not converge in 16 rounds");
}

} // namespace xlat::ir
