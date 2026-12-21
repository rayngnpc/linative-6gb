// Active-lane uniformity (lane_active.h).
#include "lane_active.h"
#include "mem_slots.h"

#include <algorithm>
#include <unordered_map>

namespace xlat::ir {

namespace {

// Stage-aware LaneForm used inside active_lane_pairs so mesh launch values and read-only slots match the stage rule.
struct ActiveForm final : LaneForm {
    mutable bool used_origins = false;
    explicit ActiveForm(const IrModule& m) : LaneForm(m) {}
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

bool pure(Op op) {
    return (op >= Op::IAdd && op <= Op::ICmp16) || (op >= Op::FAdd && op <= Op::CvtPkU8F32) ||
           (op >= Op::LNot && op <= Op::Select) || (op >= Op::MaskFromLane && op <= Op::MaskSelect) ||
           op == Op::MaskLaneBit || op == Op::Copy || op == Op::Bitcast || op == Op::Extract || op == Op::Pack64 ||
           op == Op::Lo32 || op == Op::Hi32;
}

// A load safe in every lane whatever its address (ir.h's writer contract R-1 (a): a shared-memory read range-checked or
// proven in bounds over the address's interval, a buffer or global load through the safe address, an image load only
// under its exec); a lane outside the read's exec holds some lane's source value, inside that interval. Not a scalar
// load (unpredicated) or a sample with implicit derivatives (it reads its neighbours).
bool lane_load(const IrInst& x) {
    switch (x.op) {
    case Op::LdsRead:
    case Op::BufLoad:
    case Op::BufLoadFmt:
    case Op::GlobalLoad:
    case Op::ImgLoad:
        return true;
    default:
        return false;
    }
}

bool any_load(Op op) {
    return op == Op::BufLoad || op == Op::BufLoadFmt || op == Op::GlobalLoad || op == Op::ImgLoad ||
           op == Op::ImgSample || op == Op::ImgGetResinfo || op == Op::BvhIntersect || op == Op::RayQuery ||
           op == Op::RayQueryInit || op == Op::RayQueryProceed || op == Op::RayQueryInfo || op == Op::SLoad ||
           op == Op::SBufferLoad || op == Op::UboLoad || op == Op::LdsRead;
}

// The exec operand of a load lane_load() takes; 0: none.
ValueId load_exec(const IrInst& x) {
    switch (x.op) {
    case Op::LdsRead:
        return x.args[1];
    case Op::BufLoad:
    case Op::BufLoadFmt:
        return x.extra.size() > 3 ? x.extra[3] : 0;
    case Op::GlobalLoad:
        return x.extra.empty() ? 0 : x.extra[0];
    case Op::ImgLoad:
        return x.args[0];
    default:
        return 0;
    }
}

// A3: v's class over the lanes of e, as LaneForm::under, where also a load is the same over e when every lane of e
// makes it at an address (and with operands) the same over e: the console's lanes read one word in one instruction,
// and the host's lanes read what theirs do (pass_lds orders shared-memory reads against other lanes' writes as the
// console does; a buffer load only where no store of the program can change its memory, as lane_form has it). Assumed,
// by name: no other wave writes that shared word between two lanes' reads unordered (a race on the console too).
struct Over {
    LaneForm& L;
    enum : uint8_t { O_BUSY = 1, O_W, O_V };
    FlatU64Map<uint8_t> memo;
    std::vector<uint64_t> provisional;
    FlatU64Map<uint8_t> reach_memo;
    std::vector<uint8_t> can_narrow;
    std::vector<uint8_t> in_cycle; // 1 iff block b can reach itself along >= 1 CFG edges (Tarjan SCC)
    int depth_ = 0;

    explicit Over(LaneForm& form) : L(form) {
        using C = LaneForm;
        const uint8_t lim = L.half_mode ? C::C_H : C::C_W;
        const size_t n = L.ir.insts.size();
        // Precompute in_cycle[b] for all live blocks in O(V+E) via iterative Tarjan SCC so reaches(B, B) is O(1).
        const uint32_t nb = L.nb();
        in_cycle.assign(nb, 0);
        {
            std::vector<uint32_t> dfn(nb, 0), low(nb, 0);
            std::vector<uint8_t> on_stk(nb, 0);
            std::vector<BlockId> tstk;
            std::vector<std::pair<BlockId, size_t>> cstk;
            uint32_t timer = 0;
            for (BlockId start : L.ir.rpo) {
                if (start >= nb || L.ir.blocks[start].dead || dfn[start])
                    continue;
                dfn[start] = low[start] = ++timer;
                tstk.push_back(start);
                on_stk[start] = 1;
                cstk.push_back({start, 0});
                while (!cstk.empty()) {
                    const BlockId u = cstk.back().first;
                    size_t& ei = cstk.back().second;
                    const auto& succs = L.ir.blocks[u].succs;
                    if (ei < succs.size()) {
                        const BlockId v = succs[ei++];
                        if (v >= nb || L.ir.blocks[v].dead)
                            continue;
                        if (v == u)
                            in_cycle[u] = 1;
                        if (!dfn[v]) {
                            dfn[v] = low[v] = ++timer;
                            tstk.push_back(v);
                            on_stk[v] = 1;
                            cstk.push_back({v, 0});
                        } else if (on_stk[v]) {
                            low[u] = std::min(low[u], dfn[v]);
                        }
                    } else {
                        cstk.pop_back();
                        if (!cstk.empty()) {
                            const BlockId p = cstk.back().first;
                            low[p] = std::min(low[p], low[u]);
                        }
                        if (low[u] == dfn[u]) {
                            size_t cnt = 0;
                            for (size_t k = tstk.size(); k-- > 0;) {
                                cnt++;
                                if (tstk[k] == u)
                                    break;
                            }
                            for (;;) {
                                const BlockId x = tstk.back();
                                tstk.pop_back();
                                on_stk[x] = 0;
                                if (cnt > 1)
                                    in_cycle[x] = 1;
                                if (x == u)
                                    break;
                            }
                        }
                    }
                }
            }
        }
        can_narrow.assign(n, 0);
        for (size_t v = 1; v < n; v++) {
            const IrInst& x = L.I(ValueId(v));
            if (L.cls[v] <= lim || (!L.uniform_on.empty() && L.uniform_on.count(ValueId(v))) || x.ty == Ty::B1 ||
                x.op == Op::LaneSelect || x.op == Op::Select || x.op == Op::LAnd || x.op == Op::LOr) {
                can_narrow[v] = 1;
            } else if (x.op == Op::Phi && !x.extra.empty() && L.sync[x.block] <= lim && L.floor[x.block] <= lim) {
                can_narrow[v] = 1; // conservative for uniform-block Phis (may succeed via cycle induction)
            }
        }
        for (bool changed = true; changed;) {
            changed = false;
            for (BlockId b : L.ir.rpo) {
                const IrBlock& B = L.ir.blocks[b];
                if (B.dead)
                    continue;
                for (ValueId id : B.body) {
                    if (can_narrow[id])
                        continue;
                    const IrInst& x = L.I(id);
                    if (x.op == Op::ReadFirstLane || x.op == Op::MaskAny || x.op == Op::MaskFromLane ||
                        lane::is_cross_lane(x.op) || x.op == Op::MbcntLo || x.op == Op::MbcntHi || x.op == Op::Entry ||
                        x.op == Op::LdsAtomic || lane::is_store(x.op))
                        continue;
                    const ValueId ex = lane_load(x) ? load_exec(x) : 0;
                    if (x.op == Op::LdsRead && !ex)
                        continue;
                    bool all_ok = true;
                    LaneForm::operands(x, [&](ValueId a, size_t) {
                        if (a != ex && !can_narrow[a])
                            all_ok = false;
                    });
                    if (all_ok) {
                        can_narrow[id] = 1;
                        changed = true;
                    }
                }
            }
        }
    }

    // True iff `target` is reachable from `from` along >= 1 CFG edges.
    bool reaches(BlockId from, BlockId target) {
        if (from == target && from < in_cycle.size())
            return in_cycle[from] != 0;
        const uint64_t key = (uint64_t(from) + 1) << 32 | (uint64_t(target) + 1);
        if (const uint8_t* p = reach_memo.find(key))
            return *p != 0;
        std::vector<uint8_t> seen(L.nb(), 0);
        std::vector<BlockId> work(L.ir.blocks[from].succs.begin(), L.ir.blocks[from].succs.end());
        bool found = false;
        while (!work.empty()) {
            const BlockId x = work.back();
            work.pop_back();
            if (x == target) {
                found = true;
                break;
            }
            if (x >= L.nb() || seen[x] || L.ir.blocks[x].dead)
                continue;
            seen[x] = 1;
            for (BlockId s : L.ir.blocks[x].succs)
                work.push_back(s);
        }
        reach_memo[key] = found ? 1 : 0;
        return found;
    }

    // D-P2: true iff e is defined outside every loop containing B (strictly dominates B and B cannot reach def(e)).
    bool outside_loops_of(ValueId e, BlockId B) {
        const BlockId eb = L.I(e).block;
        return eb != B && L.dominates(eb, B) && !reaches(B, eb);
    }

    uint8_t of(ValueId v, ValueId e, int depth = 0) {
        using C = LaneForm;
        const uint8_t lim = L.half_mode ? C::C_H : C::C_W;
        if (L.cls[v] <= lim)
            return L.cls[v];
        if (!can_narrow[v])
            return C::C_V;
        if (L.given_on(v, e))
            return lim;
        if (depth > 64)
            return C::C_V;
        const IrInst& x = L.I(v);
        if (x.op == Op::ReadFirstLane || x.op == Op::MaskAny || x.op == Op::MaskFromLane || lane::is_cross_lane(x.op) ||
            x.op == Op::MbcntLo || x.op == Op::MbcntHi || x.op == Op::Entry)
            return L.cls[v];
        // P1: a per-lane boolean (B1 only, never a 64-bit Mask) that e lies within is constant true over e,
        // and one excluded by e is constant false over e.
        if (x.ty == Ty::B1 && (L.within(e, v) || L.excludes(e, v) || L.excludes(v, e)))
            return C::C_U;
        bool phi_paired_e = false;
        if (x.op == Op::Phi) {
            const BlockId B = x.block;
            if (x.extra.empty() || L.sync[B] > lim || L.floor[B] > lim)
                return C::C_V;
            // D-P2: if B lies on a loop, a Phi v of B is uniform over e only when:
            //   (i)  e is a Phi of B with matching predecessors (checked per edge: v_k over e_k), or
            //   (ii) e is defined outside every loop containing B (same instance on every iteration).
            if (reaches(B, B)) {
                const IrInst& ei = L.I(e);
                if (ei.op == Op::Phi && ei.block == B && ei.extra.size() == x.extra.size()) {
                    phi_paired_e = true;
                    for (size_t k = 0; phi_paired_e && k + 1 < x.extra.size(); k += 2)
                        phi_paired_e = x.extra[k + 1] == ei.extra[k + 1];
                }
                if (!phi_paired_e && !outside_loops_of(e, B))
                    return C::C_V;
            }
        }
        const uint64_t key = uint64_t(v) << 32 | e;
        uint8_t& st = memo[key];
        if (st == O_BUSY) {
            if (x.op == Op::Phi && (phi_paired_e || outside_loops_of(e, x.block)))
                return lim;
            return C::C_V;
        }
        if (st)
            return st == O_W ? lim : C::C_V;
        st = O_BUSY;
        const size_t mark = provisional.size();
        depth_++;
        const ValueId ex = lane_load(x) ? load_exec(x) : 0;
        uint8_t c = C::C_U;
        if (x.op == Op::Phi) {
            c = std::max(L.sync[x.block], L.floor[x.block]);
            const IrInst& ei = L.I(e);
            for (size_t k = 0; k < x.extra.size() && c <= lim; k += 2) {
                const ValueId ek = phi_paired_e ? ei.extra[k] : e;
                c = std::max<uint8_t>(c, of(x.extra[k], ek, depth + 1));
            }
        } else if (x.op == Op::LaneSelect && L.within(e, x.args[0])) {
            c = of(x.args[1], e, depth + 1);
        } else if (x.op == Op::LaneSelect && (L.excludes(e, x.args[0]) || L.excludes(x.args[0], e))) {
            c = of(x.args[2], e, depth + 1);
        } else if (x.op == Op::Select && L.within(e, x.args[0])) {
            c = of(x.args[1], e, depth + 1);
        } else if (x.op == Op::Select && (L.excludes(e, x.args[0]) || L.excludes(x.args[0], e))) {
            c = of(x.args[2], e, depth + 1);
        } else if (x.op == Op::LAnd && (L.excludes(e, x.args[0]) || L.excludes(x.args[0], e) ||
                                        L.excludes(e, x.args[1]) || L.excludes(x.args[1], e))) {
            c = C::C_U;
        } else if (x.op == Op::LOr && (L.within(e, x.args[0]) || L.within(e, x.args[1]))) {
            c = C::C_U;
        } else if (x.op == Op::LdsAtomic || lane::is_store(x.op) ||
                   (any_load(x.op) && x.op != Op::LdsRead && L.stores && !L.load_unchanged(v))) {
            c = C::C_V; // memory another lane may have written
        } else if (ex && !L.within(e, ex)) {
            c = C::C_V; // a lane of e that does not load
        } else if (x.op == Op::LdsRead && !ex) {
            c = C::C_V;
        } else {
            LaneForm::operands(x, [&](ValueId a, size_t) {
                if (a != ex && c <= lim)
                    c = std::max<uint8_t>(c, of(a, e, depth + 1));
            });
        }
        uint8_t& done = memo[key];
        if (c <= lim) {
            done = O_W;
            if (depth_ > 1)
                provisional.push_back(key);
        } else {
            for (size_t k = mark; k < provisional.size(); k++)
                memo.erase(provisional[k]);
            provisional.resize(mark);
            done = O_V;
        }
        if (--depth_ == 0)
            provisional.clear();
        return c;
    }
};

// A2: what the read r makes reaches a lane only under an exec within e.
bool masked_reach(LaneForm& L, const std::vector<std::vector<ValueId>>& users_of, ValueId r, ValueId e) {
    std::vector<uint8_t> seen(L.ir.insts.size(), 0);
    std::vector<ValueId> work{r};
    seen[r] = 1;
    while (!work.empty()) {
        const ValueId t = work.back();
        work.pop_back();
        for (ValueId u : users_of[t]) {
            const IrInst& x = L.I(u);
            bool spreads = false;
            if (x.op == Op::LaneSelect) {
                if (x.args[0] == t)
                    return false; // the read decides which lanes are written
                if (x.args[2] == t)
                    spreads = true; // the old value, kept where the write's exec is off
                else if (!L.within(x.args[0], e))
                    return false;
            } else if (lane::has_effect(x)) {
                const ValueId ex = lane::effect_exec(x);
                if (!ex || ex == t || !L.within(ex, e))
                    return false; // as data or address: only lanes of the read's exec act on it
            } else if (x.op == Op::Phi || pure(x.op) || lane_load(x)) {
                spreads = true;
            } else {
                return false; // a branch, a vote, a cross-lane read, a load's address, a message
            }
            if (spreads && !seen[u]) {
                seen[u] = 1;
                work.push_back(u);
            }
        }
    }
    return true;
}

} // namespace

void active_lane_pairs_into(LaneForm& L) {
    std::unordered_map<ValueId, ValueId> pairs;
    const uint8_t lim = L.half_mode ? LaneForm::C_H : LaneForm::C_W;
    for (int round = 0; round < 8; round++) {
        L.shown_loops.clear();
        L.shown_uniform.clear();
        L.uniform_on = pairs;
        L.run_form();
        Over O{L};
        bool added = false;
        auto offer = [&](ValueId v, ValueId e) {
            if (!v || !e || v == e || L.cls[v] <= lim)
                return;
            const Ty et = L.I(e).ty;
            if (et != Ty::Mask && et != Ty::B1)
                return;
            if (O.of(v, e) > lim)
                return;
            auto [it, fresh] = pairs.emplace(v, e);
            if (fresh) {
                added = true;
            } else if (it->second != e && L.within(it->second, e) && !L.within(e, it->second)) {
                it->second = e; // strictly wider
                added = true;
            }
        };
        L.each_live([&](ValueId id) {
            const IrInst& x = L.I(id);
            switch (x.op) {
            case Op::ReadFirstLane:
                offer(x.args[0], x.args[1]);
                break;
            case Op::LaneSelect:
                offer(x.args[1], x.args[0]);
                break;
            case Op::MaskAnd:
            case Op::LAnd:
                for (int k = 0; k < 2; k++) {
                    ValueId b = x.args[k];
                    if (L.I(b).op == Op::MaskFromLane)
                        b = L.I(b).args[0];
                    offer(b, x.args[1 - k]);
                }
                break;
            case Op::MaskAndN2: {
                ValueId b = x.args[1];
                if (L.I(b).op == Op::MaskFromLane)
                    b = L.I(b).args[0];
                offer(b, x.args[0]);
                break;
            }
            case Op::MaskSelect:
            case Op::Select:
                if (L.I(x.args[1]).ty == Ty::Mask || L.I(x.args[1]).ty == Ty::B1)
                    offer(x.args[0], x.args[1]);
                if (L.I(x.args[2]).ty == Ty::Mask || L.I(x.args[2]).ty == Ty::B1)
                    offer(x.args[0], x.args[2]);
                offer(x.args[1], x.args[0]);
                break;
            case Op::MaskAny: {
                const ValueId p = L.presence[x.block];
                if (p) {
                    ValueId b = x.args[0];
                    if (L.I(b).op == Op::MaskFromLane)
                        b = L.I(b).args[0];
                    offer(b, p);
                }
                break;
            }
            default:
                break;
            }
        });
        if (!added)
            return;
    }
    // Reached max rounds with new pairs added on the final round: run_form() once more with the final pairs.
    L.shown_loops.clear();
    L.shown_uniform.clear();
    L.uniform_on = std::move(pairs);
    L.run_form();
}

std::unordered_map<ValueId, ValueId> active_lane_pairs(const IrModule& ir, bool* used_origins, bool half_mode) {
    ActiveForm L(ir);
    L.half_mode = half_mode;
    active_lane_pairs_into(L);
    if (used_origins && L.used_origins)
        *used_origins = true;
    return std::move(L.uniform_on);
}

size_t drop_active_lane_reads(LaneForm& L) {
    if (L.ir.compute_shell)
        return 0; // the test shell writes every scalar back
    bool any_rfl = false;
    for (const LaneForm::Failure& f : L.failures) {
        if (L.I(f.at).op == Op::ReadFirstLane) {
            any_rfl = true;
            break;
        }
    }
    if (!any_rfl)
        return 0;
    L.ensure_live_users();
    Over O{L};
    const size_t before = L.failures.size();
    L.failures.erase(std::remove_if(L.failures.begin(), L.failures.end(),
                                    [&](const LaneForm::Failure& f) {
                                        const IrInst& i = L.I(f.at);
                                        if (i.op != Op::ReadFirstLane)
                                            return false;
                                        const uint8_t lim = L.half_mode ? LaneForm::C_H : LaneForm::C_W;
                                        return O.of(i.args[0], i.args[1]) <= lim &&
                                               masked_reach(L, L.live_users_cache, f.at, i.args[1]);
                                    }),
                     L.failures.end());
    return before - L.failures.size();
}

} // namespace xlat::ir
