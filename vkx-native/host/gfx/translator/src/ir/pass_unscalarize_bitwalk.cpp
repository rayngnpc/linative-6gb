// Bit-walk loop un-scalarization for pass_unscalarize.
#include "pass_unscalarize_internal.h"

namespace xlat::ir::unscalar_detail {

bool Unscalarizer::is_dead_old_val_only(ValueId v, const std::unordered_set<ValueId>& ignore) const {
    // True if every live use of v (outside `ignore`) is only a Phi or LaneSelect.args[2] cycle with no real reader,
    // or a LaneSelect(p, active, cur) whose own result is only observed under predicates q => p.
    std::unordered_set<ValueId> seen;
    std::vector<ValueId> stk{v};
    while (!stk.empty()) {
        const ValueId cur = stk.back();
        stk.pop_back();
        if (!cur || !seen.insert(cur).second)
            continue;
        for (ValueId u : users[cur]) {
            if (ignore.count(u) || (m.insts[u].flags & IF_Dead))
                continue;
            const IrInst& ui = m.insts[u];
            if (ui.op == Op::Bitcast || ui.op == Op::Copy || ui.op == Op::Phi) {
                stk.push_back(u);
            } else if (ui.op == Op::LaneSelect && ui.args[2] == cur && ui.args[1] != cur) {
                // If every direct live use of `u` is itself guarded by a predicate implying `ui.args[0]`, then `cur`
                // (on `!ui.args[0]` lanes) is dead at `u` and we do not need to recurse through `u`.
                const ValueId up = ui.args[0];
                bool all_guarded = !users[u].empty();
                for (ValueId u2 : users[u]) {
                    if (ignore.count(u2) || (m.insts[u2].flags & IF_Dead))
                        continue;
                    const IrInst& u2i = m.insts[u2];
                    if ((u2i.op == Op::LaneSelect || u2i.op == Op::Select) && u2i.args[1] == u && u2i.args[0] != u &&
                        u2i.args[2] != u && b1_imp_b1(m, u2i.args[0], up))
                        continue;
                    all_guarded = false;
                    break;
                }
                if (!all_guarded)
                    stk.push_back(u);
            } else {
                return false;
            }
        }
    }
    return true;
}

bool Unscalarizer::run_bitwalk_unscalarize(PassStats* st) {
    rebuild_tables();
    const std::vector<WaveReduction> reds = find_reductions();
    std::unordered_map<ValueId, size_t> red_by_root;
    for (size_t i = 0; i < reds.size(); i++)
        if (reds[i].red_op == Op::IOr && reds[i].identity == 0)
            red_by_root[reds[i].root_result] = i;

    // For non-pixel stages, introducing a per-lane CondBranch is ONLY legal if the whole module can run in
    // WaveMode::Independent (ir.h §3B: convergent/lockstep modes forbid per-lane CondBranch).
    bool non_pixel_can_diverge = (m.stage == Stage::pixel);
    if (!non_pixel_can_diverge) {
        non_pixel_can_diverge = !m.uses_lds;
        for (BlockId b : m.rpo) {
            if (!non_pixel_can_diverge || m.blocks[b].dead)
                continue;
            for (ValueId id : m.blocks[b].body) {
                const IrInst& ins = m.insts[id];
                if (ins.flags & IF_Dead)
                    continue;
                if (ins.op == Op::Barrier || ins.op == Op::SendMsg || ins.op == Op::WorkgroupAny ||
                    is_implicit_lod_sample(ins)) {
                    non_pixel_can_diverge = false;
                    break;
                }
            }
        }
    }

    const size_t nb = m.blocks.size();
    std::vector<ValueId> rep(m.insts.size(), 0);
    bool changed = false;

    for (BlockId H : m.rpo) {
        const IrBlock& HB = m.blocks[H];
        if (HB.dead || !g.blocks[H].header || HB.preds.size() != 2)
            continue;
        BlockId pre = ~0u, L = ~0u;
        for (BlockId p : HB.preds)
            (g.is_back(p, H) ? L : pre) = p;
        if (pre == ~0u || L == ~0u)
            continue;

        // Collect natural loop blocks of H.
        std::unordered_set<BlockId> loop_blks = {H, L};
        std::vector<BlockId> stk = {L};
        while (!stk.empty()) {
            const BlockId u = stk.back();
            stk.pop_back();
            if (u == H)
                continue;
            for (BlockId p : m.blocks[u].preds)
                if (!m.blocks[p].dead && loop_blks.insert(p).second)
                    stk.push_back(p);
        }
        // Single-entry check: no block other than H has a predecessor outside loop_blks.
        bool single_entry = true;
        for (BlockId b : loop_blks) {
            if (b == H)
                continue;
            for (BlockId p : m.blocks[b].preds)
                if (!loop_blks.count(p)) {
                    single_entry = false;
                    break;
                }
            if (!single_entry)
                break;
        }
        if (!single_entry)
            continue;

        // Find the loop's single exit block: the latch L (or its immediate predecessor) must end in CondBranch on
        // remaining mask != 0 back to H (or to pre-latch L -> H).
        // Handle both direct latch L -> H / exit AND split latch: latch_cmp_blk -> {exit, L} where L -> H (like 21022:
        // bb104 branches to bb105 [exit] or bb45 [L], and bb45 unconditionally branches to bb46 [H]!).
        BlockId latch_br_blk = L;
        if (m.blocks[L].term && m.insts[m.blocks[L].term].op == Op::Branch && m.blocks[L].preds.size() == 1 &&
            loop_blks.count(m.blocks[L].preds[0])) {
            latch_br_blk = m.blocks[L].preds[0];
        }
        if (!m.blocks[latch_br_blk].term || m.insts[m.blocks[latch_br_blk].term].op != Op::CondBranch)
            continue;
        const IrInst& ltm = m.insts[m.blocks[latch_br_blk].term];
        const BlockId lt_taken = cbranch_taken(ltm.imm);
        const BlockId lt_fall = cbranch_fall(ltm.imm);
        BlockId back_tgt = ~0u, exit_blk = ~0u;
        if (lt_taken == H || lt_taken == L) {
            back_tgt = lt_taken;
            exit_blk = lt_fall;
        } else if (lt_fall == H || lt_fall == L) {
            back_tgt = lt_fall;
            exit_blk = lt_taken;
        } else {
            continue;
        }
        if (loop_blks.count(exit_blk))
            continue;
        // Single-exit check: every edge leaving loop_blks goes from latch_br_blk to exit_blk.
        bool single_exit = true;
        for (BlockId b : loop_blks)
            for (BlockId s : m.blocks[b].succs)
                if (!loop_blks.count(s) && !(b == latch_br_blk && s == exit_blk))
                    single_exit = false;
        if (!single_exit)
            continue;

        // Look for `bit_idx = IFF1(rem)` in H!
        ValueId ff1_id = 0, rem_phi = 0;
        for (ValueId id : HB.body) {
            const IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || ins.op != Op::IFF1)
                continue;
            const ValueId r = strip_copy_bitcast(m, ins.args[0]);
            if (r && m.insts[r].op == Op::Phi && m.insts[r].block == H) {
                ff1_id = id;
                rem_phi = r;
                break;
            }
        }
        if (!ff1_id || !rem_phi)
            continue;

        // Get rem_phi's init (from pre) and back (from L).
        ValueId rem_init = 0, rem_back = 0;
        for (size_t k = 0; k + 1 < m.insts[rem_phi].extra.size(); k += 2) {
            if (m.insts[rem_phi].extra[k + 1] == pre)
                rem_init = m.insts[rem_phi].extra[k];
            else if (m.insts[rem_phi].extra[k + 1] == L)
                rem_back = m.insts[rem_phi].extra[k];
        }
        rem_init = strip_copy_bitcast(m, rem_init);
        rem_back = strip_copy_bitcast(m, rem_back);
        if (!rem_init || !rem_back)
            continue;

        // Find `bit_mask = IShl(1, bit_idx)` or `IShl(1, IAnd(bit_idx, 31))` in H.
        ValueId bit_mask_id = 0;
        for (ValueId id : HB.body) {
            const IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || ins.op != Op::IShl)
                continue;
            uint32_t c1 = 0;
            if (!m.is_const32(ins.args[0], c1) || c1 != 1u)
                continue;
            const ValueId sh = strip_copy(m, ins.args[1]);
            if (sh == ff1_id) {
                bit_mask_id = id;
                break;
            }
            if (sh && m.insts[sh].op == Op::IAnd) {
                uint32_t c31 = 0;
                if ((strip_copy(m, m.insts[sh].args[0]) == ff1_id && m.is_const32(m.insts[sh].args[1], c31) &&
                     c31 == 31u) ||
                    (strip_copy(m, m.insts[sh].args[1]) == ff1_id && m.is_const32(m.insts[sh].args[0], c31) &&
                     c31 == 31u)) {
                    bit_mask_id = id;
                    break;
                }
            }
        }
        if (!bit_mask_id)
            continue;

        // Verify rem_back clears bit_mask from rem_phi: IXor(rem_phi, bit_mask), IAndN2(rem_phi, bit_mask),
        // or IAnd(rem_phi, ISub(rem_phi, 1)).
        const IrInst& rbi = m.insts[rem_back];
        bool valid_clear = false;
        if (rbi.op == Op::IXor) {
            const ValueId a0 = strip_copy_bitcast(m, rbi.args[0]), a1 = strip_copy_bitcast(m, rbi.args[1]);
            valid_clear = (a0 == rem_phi && a1 == bit_mask_id) || (a1 == rem_phi && a0 == bit_mask_id);
        } else if (rbi.op == Op::IAndN2) {
            valid_clear =
                strip_copy_bitcast(m, rbi.args[0]) == rem_phi && strip_copy_bitcast(m, rbi.args[1]) == bit_mask_id;
        }
        if (!valid_clear)
            continue;

        // Verify latch branch exits iff next_rem == 0 (i.e. rem_phi == bit_mask OR rem_back == 0).
        ValueId lc = strip_copy(m, ltm.args[0]);
        bool linv = false;
        if (lc && m.insts[lc].op == Op::LNot) {
            linv = true;
            lc = strip_copy(m, m.insts[lc].args[0]);
        }
        if (!lc || m.insts[lc].op != Op::ICmp)
            continue;
        const CmpPred lpred = CmpPred(m.insts[lc].sub & 0xfu);
        if (lpred != CmpPred::EQ && lpred != CmpPred::NE)
            continue;
        const bool is_eq = (lpred == CmpPred::EQ) ^ linv;
        // Back-edge should be taken when NOT zero (i.e., if is_eq tests ==0/==bit_mask, then fall must be back_tgt).
        const bool branch_matches = is_eq ? (lt_fall == back_tgt) : (lt_taken == back_tgt);
        if (!branch_matches)
            continue;
        const ValueId la0 = strip_copy_bitcast(m, m.insts[lc].args[0]);
        const ValueId la1 = strip_copy_bitcast(m, m.insts[lc].args[1]);
        uint32_t cz = 0;
        const bool cmp_rem_bit = (la0 == rem_phi && la1 == bit_mask_id) || (la1 == rem_phi && la0 == bit_mask_id);
        const bool cmp_next_z = (la0 == rem_back && m.is_const32(la1, cz) && cz == 0) ||
                                (la1 == rem_back && m.is_const32(la0, cz) && cz == 0);
        if (!cmp_rem_bit && !cmp_next_z)
            continue;

        // Verify zero-skip guard dominates H: `pre`'s predecessor (or `pre` itself) branches on `rem_init == 0` ->
        // exit_blk!
        BlockId guard_blk = pre;
        if (m.blocks[pre].term && m.insts[m.blocks[pre].term].op == Op::Branch && m.blocks[pre].preds.size() == 1)
            guard_blk = m.blocks[pre].preds[0];
        if (!m.blocks[guard_blk].term || m.insts[m.blocks[guard_blk].term].op != Op::CondBranch)
            continue;
        const IrInst& gtm = m.insts[m.blocks[guard_blk].term];
        const BlockId gt_taken = cbranch_taken(gtm.imm);
        const BlockId gt_fall = cbranch_fall(gtm.imm);
        ValueId gc = strip_copy(m, gtm.args[0]);
        bool ginv = false;
        if (gc && m.insts[gc].op == Op::LNot) {
            ginv = true;
            gc = strip_copy(m, m.insts[gc].args[0]);
        }
        if (!gc || m.insts[gc].op != Op::ICmp)
            continue;
        const CmpPred gpred = CmpPred(m.insts[gc].sub & 0xfu);
        if (gpred != CmpPred::EQ && gpred != CmpPred::NE)
            continue;
        const ValueId ga0 = strip_copy_bitcast(m, m.insts[gc].args[0]);
        const ValueId ga1 = strip_copy_bitcast(m, m.insts[gc].args[1]);
        uint32_t gcz = 0;
        const bool g_tests_rem_init = (ga0 == rem_init && m.is_const32(ga1, gcz) && gcz == 0) ||
                                      (ga1 == rem_init && m.is_const32(ga0, gcz) && gcz == 0);
        if (!g_tests_rem_init)
            continue;
        const bool g_is_eq = (gpred == CmpPred::EQ) ^ ginv;
        const BlockId g_zero_tgt = g_is_eq ? gt_taken : gt_fall;
        const BlockId g_nz_tgt = g_is_eq ? gt_fall : gt_taken;
        if (g_zero_tgt != exit_blk || (g_nz_tgt != pre && g_nz_tgt != H))
            continue;

        // Check whether rem_init is an OR-reduction OR already a per-lane mask (e.g. after Sub-pass 2B)!
        const WaveReduction* red = nullptr;
        if (auto it = red_by_root.find(rem_init); it != red_by_root.end())
            red = &reds[it->second];
        if (red && !non_pixel_can_diverge)
            continue; // Cannot introduce per-lane loop in convergent/lockstep non-pixel shader!

        const ValueId expected_mask = red ? strip_copy_bitcast(m, red->my_val) : rem_init;

        // Look for the per-lane bit test in H:
        //   has_bit = IAnd(bit_mask_id, my_mask)   [where my_mask matches expected_mask]
        //   lane_has_bit = ICmp(NE/EQ, has_bit, 0) [possibly through LaneSelect(ls_pred, bitcast(has_bit), old)]
        ValueId bit_test_cmp = 0;
        ValueId bit_test_ls_pred = 0;
        bool bit_test_is_ne = true;
        for (ValueId id : HB.body) {
            const IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || ins.op != Op::ICmp)
                continue;
            const CmpPred cp = CmpPred(ins.sub & 0xfu);
            if (cp != CmpPred::NE && cp != CmpPred::EQ)
                continue;
            uint32_t zc = 0;
            ValueId other = 0;
            if (m.is_const32(ins.args[0], zc) && zc == 0)
                other = ins.args[1];
            else if (m.is_const32(ins.args[1], zc) && zc == 0)
                other = ins.args[0];
            else
                continue;
            other = strip_copy_bitcast(m, other);
            ValueId ls_pred = 0;
            // Unwrap optional LaneSelect(outer_exec, has_bit, old).
            if (other && m.insts[other].op == Op::LaneSelect) {
                if (!red || !red->exec_b1 || b1_imp_b1(m, red->exec_b1, m.insts[other].args[0])) {
                    ls_pred = strip_copy(m, m.insts[other].args[0]);
                    other = strip_copy_bitcast(m, m.insts[other].args[1]);
                }
            }
            if (!other || m.insts[other].op != Op::IAnd)
                continue;
            const ValueId aa = strip_copy_bitcast(m, m.insts[other].args[0]);
            const ValueId ab = strip_copy_bitcast(m, m.insts[other].args[1]);
            auto matches_my_mask = [&](ValueId cand) -> bool {
                if (cand == expected_mask)
                    return true;
                // Unwrap LaneSelect(exec_b1, expected_mask, _) if expected_mask is the raw load.
                if (cand && m.insts[cand].op == Op::LaneSelect &&
                    strip_copy_bitcast(m, m.insts[cand].args[1]) == expected_mask)
                    return true;
                if (expected_mask && m.insts[expected_mask].op == Op::LaneSelect &&
                    strip_copy_bitcast(m, m.insts[expected_mask].args[1]) == cand)
                    return true;
                return false;
            };
            if ((aa == bit_mask_id && matches_my_mask(ab)) || (ab == bit_mask_id && matches_my_mask(aa))) {
                // If unwrapped through LaneSelect(ls_pred, ...), verify every live user of bit_test_cmp is gated by
                // `LAnd(p, bit_test_cmp)` where `p => ls_pred` (so inactive lanes of ls_pred never observe the fold).
                bool users_ok = true;
                if (ls_pred) {
                    for (ValueId u : users[id]) {
                        if (m.insts[u].flags & IF_Dead)
                            continue;
                        const IrInst& ui = m.insts[u];
                        if (ui.op != Op::LAnd) {
                            users_ok = false;
                            break;
                        }
                        const ValueId peer = (strip_copy(m, ui.args[0]) == id) ? ui.args[1] : ui.args[0];
                        if (!b1_imp_b1(m, peer, ls_pred)) {
                            users_ok = false;
                            break;
                        }
                    }
                }
                if (!users_ok)
                    continue;
                bit_test_cmp = id;
                bit_test_ls_pred = ls_pred;
                bit_test_is_ne = (cp == CmpPred::NE);
                break;
            }
        }
        (void)bit_test_ls_pred;
        if (!bit_test_cmp)
            continue;

        // If un-scalarizing a live WaveReduction (red != nullptr), verify full loop soundness!
        if (red) {
            // Check rem_init (wave_or) has no uses outside guard_blk's cmp and rem_phi!
            bool extra_use = false;
            for (ValueId u : users[rem_init]) {
                if (m.insts[u].flags & IF_Dead)
                    continue;
                const ValueId us = strip_copy(m, u);
                if (u == gc || us == rem_phi)
                    continue;
                if (m.insts[u].op == Op::Bitcast || m.insts[u].op == Op::Copy) {
                    for (ValueId u2 : users[u]) {
                        if (m.insts[u2].flags & IF_Dead)
                            continue;
                        if (u2 != gc && u2 != rem_phi && m.insts[u2].op != Op::LaneSelect) {
                            extra_use = true;
                            break;
                        }
                    }
                    if (extra_use)
                        break;
                    continue;
                }
                extra_use = true;
                break;
            }
            if (extra_use)
                continue;
            if (red->final_vec != red->root_result && !is_dead_old_val_only(red->final_vec, red->chain_ops))
                continue;

            // Check H ends in CondBranch on MaskAny(body_exec) skipping to latch_br_blk (a Case-1 diamond) and check
            // the entire loop body is free of side effects, implicit-LOD, and non-Case-1 cross-lane ops!
            if (!HB.term || m.insts[HB.term].op != Op::CondBranch)
                continue;
            const IrInst& htm = m.insts[HB.term];
            ValueId hc = strip_copy(m, htm.args[0]);
            bool hinv = false;
            if (hc && m.insts[hc].op == Op::LNot && users[hc].size() == 1) {
                hc = strip_copy(m, m.insts[hc].args[0]);
                hinv = true;
            }
            if (!hc || m.insts[hc].op != Op::MaskAny || users[hc].size() != 1)
                continue;
            const BlockId h_nz = hinv ? cbranch_fall(htm.imm) : cbranch_taken(htm.imm);
            const BlockId h_z = hinv ? cbranch_taken(htm.imm) : cbranch_fall(htm.imm);
            if (h_z != latch_br_blk || m.blocks[h_nz].preds.size() != 1 || !g.dominates(H, h_nz))
                continue;
            std::vector<BlockId> body_blks;
            std::vector<uint8_t> in_body(nb, 0);
            std::vector<BlockId> dstk{h_nz};
            while (!dstk.empty()) {
                const BlockId x = dstk.back();
                dstk.pop_back();
                if (x == H || m.blocks[x].dead || in_body[x])
                    continue;
                in_body[x] = 1;
                body_blks.push_back(x);
                for (BlockId ch : dom_children[x])
                    dstk.push_back(ch);
            }
            const ValueId body_mask = strip_copy(m, m.insts[hc].args[0]);
            const std::unordered_set<ValueId> empty_ign;
            if (!check_case1_arm_per_lane(H, body_mask, body_blks, latch_br_blk, empty_ign))
                continue;

            // Check no side effects or cross-lane ops in H, L, latch_br_blk either (other than hc = MaskAny)!
            bool hdr_ok = true;
            for (BlockId b : {H, L, latch_br_blk}) {
                for (ValueId id : m.blocks[b].body) {
                    const IrInst& ins = m.insts[id];
                    if ((ins.flags & IF_Dead) || id == hc)
                        continue;
                    if (is_side_effect_op(ins.op) || is_implicit_lod_sample(ins) || is_cross_lane_op(ins.op) ||
                        ins.op == Op::MaskAny) {
                        hdr_ok = false;
                        break;
                    }
                }
                if (!hdr_ok)
                    break;
            }
            if (!hdr_ok)
                continue;

            // Commit Pattern 2A un-scalarization:
            // 1. Replace rem_init (wave_or) -> masked_val (select(exec_b1, my_mask, 0))!
            ValueId new_init = red->masked_val;
            if (m.insts[new_init].ty != Ty::U32) {
                if (m.insts[new_init].op == Op::Bitcast && m.insts[m.insts[new_init].args[0]].ty == Ty::U32) {
                    new_init = m.insts[new_init].args[0];
                } else {
                    IrInst bc{};
                    bc.op = Op::Bitcast;
                    bc.ty = Ty::U32;
                    bc.block = red->block;
                    bc.args[0] = new_init;
                    bc.orig_pc = m.insts[red->root_result].orig_pc;
                    const ValueId bcid = ValueId(m.insts.size());
                    m.insts.push_back(bc);
                    auto& bd = m.blocks[red->block].body;
                    bd.insert(std::find(bd.begin(), bd.end(), red->root_result), bcid);
                    rep.resize(m.insts.size(), 0);
                    new_init = bcid;
                }
            }
            rep[red->root_result] = new_init;
            m.insts[red->root_result].flags |= IF_Dead;
            if (red->final_vec != red->root_result) {
                rep[red->final_vec] = new_init;
                m.insts[red->final_vec].flags |= IF_Dead;
            }
            // 2. Fold bit_test_cmp -> true (or false if EQ) AND hc (MaskAny(body_mask)) -> true!
            rep[bit_test_cmp] = m.cbool(bit_test_is_ne);
            m.insts[bit_test_cmp].flags |= IF_Dead;
            rep[hc] = m.cbool(true);
            m.insts[hc].flags |= IF_Dead;
            // 3. Tag every descriptor consumer in loop_blks transitively depending on ff1_id with IF_NonUniform!
            std::unordered_set<ValueId> tainted{ff1_id};
            std::vector<ValueId> tw{ff1_id};
            while (!tw.empty()) {
                const ValueId x = tw.back();
                tw.pop_back();
                for (ValueId u : users[x]) {
                    if ((m.insts[u].flags & IF_Dead) || !loop_blks.count(m.insts[u].block))
                        continue;
                    if (is_descriptor_consumer(m.insts[u].op))
                        m.insts[u].flags |= IF_NonUniform;
                    if (tainted.insert(u).second)
                        tw.push_back(u);
                }
            }
            changed = true;
            if (st)
                st->unscalarized_bitwalk_loops++;
            continue;
        }

        // Case where rem_init is ALREADY `expected_mask` (e.g. after Sub-pass 2B eliminated the quad-uniform
        // reduction!): `(my_mask & (1 << ff1(rem))) != 0` is STILL a loop invariant (always true!), so fold
        // bit_test_cmp -> true (or false if EQ)!
        // Soundness: rem starts at my_mask != 0 (zero-skip guard dominates H), each iteration clears one bit
        // `rem ^= bit_mask`, and back-edge only repeats while `next_rem != 0`, so `(rem & my_mask) == rem != 0`
        // holds on every iteration at H -> `(my_mask & (1 << ff1(rem))) != 0` is identically TRUE!
        rep[bit_test_cmp] = m.cbool(bit_test_is_ne);
        m.insts[bit_test_cmp].flags |= IF_Dead;
        // Also if H's MaskAny(body_mask) simplifies immediately because body_mask = MaskFromLane(LAnd(outer_b1,
        // bit_test_cmp)) and outer_b1's mask is known non-empty at H, fold that MaskAny -> true!
        if (HB.term && m.insts[HB.term].op == Op::CondBranch) {
            ValueId hc = strip_copy(m, m.insts[HB.term].args[0]);
            if (hc && m.insts[hc].op == Op::LNot)
                hc = strip_copy(m, m.insts[hc].args[0]);
            if (hc && m.insts[hc].op == Op::MaskAny) {
                const ValueId bm = strip_copy(m, m.insts[hc].args[0]);
                if (bm && m.insts[bm].op == Op::MaskFromLane) {
                    const ValueId bb1 = strip_copy(m, m.insts[bm].args[0]);
                    if (bb1 && m.insts[bb1].op == Op::LAnd) {
                        const ValueId o0 = strip_copy(m, m.insts[bb1].args[0]);
                        const ValueId o1 = strip_copy(m, m.insts[bb1].args[1]);
                        ValueId outer_b1 = 0;
                        if (o0 == bit_test_cmp && bit_test_is_ne)
                            outer_b1 = o1;
                        else if (o1 == bit_test_cmp && bit_test_is_ne)
                            outer_b1 = o0;
                        if (outer_b1) {
                            // Check if any dominating non-empty mask E satisfies active_b1(E) => outer_b1!
                            for (ValueId dm : dominating_nonzero_masks(H)) {
                                if (b1_implies_pred_under_mask(dm, mask_to_b1(dm), outer_b1)) {
                                    rep[hc] = m.cbool(true);
                                    m.insts[hc].flags |= IF_Dead;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
        changed = true;
        if (st)
            st->unscalarized_bitwalk_loops++;
    }

    if (changed)
        apply_replacements(rep);
    return changed;
}

} // namespace xlat::ir::unscalar_detail
