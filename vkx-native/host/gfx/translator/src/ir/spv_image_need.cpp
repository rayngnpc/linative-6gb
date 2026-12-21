// Static sampler provenance and predicate-need solver for spv_image.
#include "ir_eval.h"
#include "spv_image_internal.h"
#include "walk_memo.h"

#include <unordered_map>
#include <utility>

namespace xlat::ir::image {

static thread_local ImageQueryScope* t_scope = nullptr;

ImageQueryScope::ImageQueryScope() : outer_(t_scope) {
    t_scope = this;
}
ImageQueryScope::~ImageQueryScope() {
    t_scope = outer_;
}

// --- Samplers (design 5.3) ---------------------------------------------------------------------------------------

// The value of a 32-bit word every operand of which is constant, as scalar instructions compute it: a sampler's
// literal written by `s_brev_b32 s42, 40`, an offset `s_add` of two constants. Today's translator follows constants
// through every scalar operation; so does this, through the form's shared evaluator (ir_eval.h): passes do not run
// by default.
// Whether lane bit a implies e: the same value, the same mask's lane bit, or a conjunction one of whose sides does.
bool lane_bit_implies(const IrModule& ir, ValueId a, ValueId e, int depth) {
    if (a == e)
        return true;
    if (depth > 16)
        return false;
    const IrInst &d = ir.insts[a], &t = ir.insts[e];
    if (d.op == Op::MaskLaneBit && t.op == Op::MaskLaneBit && d.args[0] == t.args[0])
        return true;
    return d.op == Op::LAnd &&
           (lane_bit_implies(ir, d.args[0], e, depth + 1) || lane_bit_implies(ir, d.args[1], e, depth + 1));
}

bool const_u32(const IrModule& ir, ValueId v, uint32_t& out) {
    const IrInst& d = ir.insts[v];
    switch (d.op) {
    case Op::Const32:
        out = uint32_t(d.imm);
        return true;
    case Op::Copy:
        return const_u32(ir, d.args[0], out);
    case Op::Bitcast:
        return d.ty == Ty::U32 && ir.insts[d.args[0]].ty == Ty::F32 && const_u32(ir, d.args[0], out);
    default:
        break;
    }
    if (d.ty != Ty::U32 || d.op < Op::IAdd || d.op > Op::IXad)
        return false;
    uint32_t a[4] = {};
    for (int k = 0; k < 4 && d.args[k]; k++)
        if (!const_u32(ir, d.args[k], a[k]))
            return false;
    return eval_u32(d.op, a, out);
}

// Covering-predicate tracker for sampler_word(): a conjunction of boolean literals (atom == sign) that must hold for

bool is_per_lane_mask_any(const Need& n, const IrInst& vi) {
    return n.indep_mask_any || (n.indep_per_lane && (vi.flags & IF_PerLane) && (vi.flags & IF_QuadOutsideZero));
}

bool mask_const_bool(const IrModule& ir, uint64_t imm, bool& out) {
    const uint64_t all = ir.wave == 32 ? 0xffffffffULL : ~0ULL;
    const uint64_t m = imm & all;
    if (m == 0) {
        out = false;
        return true;
    }
    if (m == all) {
        out = true;
        return true;
    }
    return false;
}

bool const_bool_or_mask(const IrModule& ir, ValueId v, bool& out) {
    if (!v)
        return false;
    const IrInst& i = ir.insts[v];
    if (i.op == Op::Copy || i.op == Op::MaskFromLane || i.op == Op::MaskLaneBit)
        return const_bool_or_mask(ir, i.args[0], out);
    if (i.op == Op::ConstBool) {
        out = i.imm != 0;
        return true;
    }
    if (i.op == Op::MaskConst)
        return mask_const_bool(ir, i.imm, out);
    return false;
}

// Structural equivalence of per-lane bit semantics between two B1/Mask SSA values (bridges Mask ops kept for
// `mask_any` branches with the parallel B1 trees produced by pass_masks).
bool same_lane_bit_impl(const IrModule& ir, ValueId a, ValueId b, int depth,
                        std::unordered_map<uint64_t, uint8_t>& memo, bool& hit_limit) {
    if (a == b)
        return true;
    if (!a || !b)
        return false;
    if (depth > 12) {
        hit_limit = true;
        return false;
    }
    auto strip = [&](ValueId x) {
        for (int k = 0; k < 8 && x; k++) {
            const Op op = ir.insts[x].op;
            if (op == Op::Copy || op == Op::MaskFromLane || op == Op::MaskLaneBit)
                x = ir.insts[x].args[0];
            else
                break;
        }
        return x;
    };
    a = strip(a);
    b = strip(b);
    if (a == b)
        return true;
    bool ca = false, cb = false;
    if (const_bool_or_mask(ir, a, ca) && const_bool_or_mask(ir, b, cb))
        return ca == cb;
    const IrInst& ia = ir.insts[a];
    const IrInst& ib = ir.insts[b];
    auto is_not = [](Op op) { return op == Op::LNot || op == Op::MaskNot; };
    auto is_and = [](Op op) { return op == Op::LAnd || op == Op::MaskAnd; };
    auto is_or = [](Op op) { return op == Op::LOr || op == Op::MaskOr; };
    auto is_xor = [](Op op) { return op == Op::LXor || op == Op::MaskXor; };
    auto is_sel = [](Op op) { return op == Op::Select || op == Op::MaskSelect; };
    const bool compound = (is_not(ia.op) && is_not(ib.op)) || (is_and(ia.op) && is_and(ib.op)) ||
                          (is_or(ia.op) && is_or(ib.op)) || (is_xor(ia.op) && is_xor(ib.op)) ||
                          (ia.op == Op::MaskAndN2 && ib.op == Op::MaskAndN2) ||
                          (ia.op == Op::MaskAndN2 && is_and(ib.op)) || (ib.op == Op::MaskAndN2 && is_and(ia.op)) ||
                          (is_sel(ia.op) && is_sel(ib.op));
    if (!compound)
        return false;
    if (a > b)
        std::swap(a, b);
    const uint64_t key = (uint64_t(a) << 32) | uint64_t(b);
    if (const auto it = memo.find(key); it != memo.end())
        return it->second == 2;
    bool local_lim = false;
    auto rec = [&](ValueId x, ValueId y) { return same_lane_bit_impl(ir, x, y, depth + 1, memo, local_lim); };
    const IrInst& ja = ir.insts[a];
    const IrInst& jb = ir.insts[b];
    auto same2_comm = [&](ValueId a0, ValueId a1, ValueId b0, ValueId b1) {
        return (rec(a0, b0) && rec(a1, b1)) || (rec(a0, b1) && rec(a1, b0));
    };
    bool res = false;
    if (is_not(ja.op) && is_not(jb.op))
        res = rec(ja.args[0], jb.args[0]);
    else if (is_and(ja.op) && is_and(jb.op))
        res = same2_comm(ja.args[0], ja.args[1], jb.args[0], jb.args[1]);
    else if (is_or(ja.op) && is_or(jb.op))
        res = same2_comm(ja.args[0], ja.args[1], jb.args[0], jb.args[1]);
    else if (is_xor(ja.op) && is_xor(jb.op))
        res = same2_comm(ja.args[0], ja.args[1], jb.args[0], jb.args[1]);
    else if (ja.op == Op::MaskAndN2 && jb.op == Op::MaskAndN2)
        res = rec(ja.args[0], jb.args[0]) && rec(ja.args[1], jb.args[1]);
    else {
        auto match_andn2 = [&](const IrInst& an2, const IrInst& land) {
            const ValueId l0 = strip(land.args[0]), l1 = strip(land.args[1]);
            if (is_not(ir.insts[l1].op) && rec(an2.args[0], l0) && rec(an2.args[1], ir.insts[l1].args[0]))
                return true;
            if (is_not(ir.insts[l0].op) && rec(an2.args[0], l1) && rec(an2.args[1], ir.insts[l0].args[0]))
                return true;
            return false;
        };
        if (ja.op == Op::MaskAndN2 && is_and(jb.op))
            res = match_andn2(ja, jb);
        else if (jb.op == Op::MaskAndN2 && is_and(ja.op))
            res = match_andn2(jb, ja);
        else if (is_sel(ja.op) && is_sel(jb.op))
            res = rec(ja.args[0], jb.args[0]) && rec(ja.args[1], jb.args[1]) && rec(ja.args[2], jb.args[2]);
    }
    if (res)
        memo[key] = 2;
    else if (!local_lim)
        memo[key] = 1;
    else
        hit_limit = true;
    return res;
}

bool same_lane_bit(const IrModule& ir, ValueId a, ValueId b) {
    if (a == b)
        return true;
    if (!a || !b)
        return false;
    auto strip = [&](ValueId x) {
        for (int k = 0; k < 8 && x; k++) {
            const Op op = ir.insts[x].op;
            if (op == Op::Copy || op == Op::MaskFromLane || op == Op::MaskLaneBit)
                x = ir.insts[x].args[0];
            else
                break;
        }
        return x;
    };
    a = strip(a);
    b = strip(b);
    if (a == b)
        return true;
    bool ca = false, cb = false;
    if (const_bool_or_mask(ir, a, ca) && const_bool_or_mask(ir, b, cb))
        return ca == cb;
    const Op oa = ir.insts[a].op, ob = ir.insts[b].op;
    auto is_not = [](Op op) { return op == Op::LNot || op == Op::MaskNot; };
    auto is_and = [](Op op) { return op == Op::LAnd || op == Op::MaskAnd; };
    auto is_or = [](Op op) { return op == Op::LOr || op == Op::MaskOr; };
    auto is_xor = [](Op op) { return op == Op::LXor || op == Op::MaskXor; };
    auto is_sel = [](Op op) { return op == Op::Select || op == Op::MaskSelect; };
    if (!((is_not(oa) && is_not(ob)) || (is_and(oa) && is_and(ob)) || (is_or(oa) && is_or(ob)) ||
          (is_xor(oa) && is_xor(ob)) || (oa == Op::MaskAndN2 && ob == Op::MaskAndN2) ||
          (oa == Op::MaskAndN2 && is_and(ob)) || (ob == Op::MaskAndN2 && is_and(oa)) || (is_sel(oa) && is_sel(ob))))
        return false;
    auto search = [&] {
        std::unordered_map<uint64_t, uint8_t> memo;
        bool lim = false;
        return same_lane_bit_impl(ir, a, b, 0, memo, lim);
    };
    if (!t_scope)
        return search();
    auto [it, fresh] = t_scope->lane_bits.try_emplace({&ir, uint64_t(a) << 32 | b});
    if (fresh)
        it->second = search();
    return it->second;
}

// Loop-invariant dominance predicate analysis (R2-1 / R3-1 / R3-2): when crossing a retreating Phi at loop header
// `hdr`, restrict `Need` to literals whose SSA definition strictly dominates `hdr` (hence immutable across every
// iteration of that loop). Current-iteration facts from inside a loop can never prune an earlier iteration, while
// loop-invariant facts (e.g. a disjoint-exec mask defined before the loop in VS_Transform_VfxVBuffer) remain sound
// across every arm.
bool is_retreating_edge(const Cfg& g, BlockId pred, BlockId dst) {
    return pred >= g.blocks.size() || dst >= g.blocks.size() || g.blocks[pred].rpo == ~0u || g.blocks[dst].rpo == ~0u ||
           g.blocks[pred].rpo >= g.blocks[dst].rpo || g.is_back(pred, dst);
}

bool phi_has_retreating(const Cfg& g, const IrInst& phi) {
    for (size_t k = 0; k + 1 < phi.extra.size(); k += 2)
        if (is_retreating_edge(g, BlockId(phi.extra[k + 1]), phi.block))
            return true;
    return false;
}

// The blocks `src` reaches over one edge or more, as a bit per block.
static std::vector<uint64_t> reached_from(const Cfg& g, BlockId src) {
    std::vector<uint64_t> seen((g.blocks.size() + 63) / 64, 0);
    std::vector<BlockId> stk{src};
    while (!stk.empty()) {
        const Cfg::Block& B = g.blocks[stk.back()];
        stk.pop_back();
        for (uint32_t k = 0; k < B.nsucc; k++) {
            const BlockId s = g.succ[B.succ_at + k];
            if (s < g.blocks.size() && !(seen[s / 64] >> (s % 64) & 1)) {
                seen[s / 64] |= uint64_t(1) << (s % 64);
                stk.push_back(s);
            }
        }
    }
    return seen;
}

// Whether `src` reaches `dst` (itself included). Inside a ImageQueryScope a source's reachable set is found once.
bool cfg_reaches(const Cfg& g, BlockId src, BlockId dst) {
    if (src == dst)
        return true;
    if (src >= g.blocks.size() || dst >= g.blocks.size())
        return false;
    if (!t_scope) {
        const std::vector<uint64_t> seen = reached_from(g, src);
        return (seen[dst / 64] >> (dst % 64) & 1) != 0;
    }
    auto [it, fresh] = t_scope->from.try_emplace({&g, src});
    if (fresh)
        it->second = reached_from(g, src);
    return (it->second[dst / 64] >> (dst % 64) & 1) != 0;
}

bool invariant_across_header(const IrModule& ir, const Cfg& g, ValueId v, BlockId hdr) {
    if (!v || v >= ir.insts.size())
        return false;
    const IrInst& d = ir.insts[v];
    if (d.op == Op::ConstBool || d.op == Op::MaskConst || d.op == Op::Const32 || d.op == Op::Const64)
        return true;
    const BlockId db = d.block;
    if (db == hdr || db >= g.blocks.size() || hdr >= g.blocks.size() || g.blocks[db].rpo == ~0u ||
        g.blocks[hdr].rpo == ~0u)
        return false;
    if (g.dominates(db, hdr))
        return true;
    // Also invariant when def(v) strictly precedes `hdr` (e.g. inside an acyclic SkipPiece diamond before `hdr`):
    // `db` can reach `hdr` and no path from `hdr` can ever reach `db` (so `db` is not in `hdr`'s loop, not after
    // `hdr`, not in any enclosing loop with `hdr`, and not in a parallel branch).
    return cfg_reaches(g, db, hdr) && !cfg_reaches(g, hdr, db);
}

Need restrict_need_to_header(const IrModule& ir, const Cfg& g, const Need& n, BlockId hdr, bool& dropped) {
    Need out;
    out.indep_mask_any = n.indep_mask_any;
    out.indep_per_lane = n.indep_per_lane;
    dropped = false;
    for (const auto& l : n.lits) {
        if (invariant_across_header(ir, g, l.atom, hdr))
            out.lits.push_back(l);
        else
            dropped = true;
    }
    return out;
}

// If `pr -> dst` is a forward CondBranch edge (taken != fall), sets `cond` and `edge_sign` and returns true.
bool fwd_cbranch_edge(const IrModule& ir, const Cfg& g, BlockId pr, BlockId dst, ValueId& cond, bool& edge_sign) {
    if (pr >= ir.blocks.size() || !ir.blocks[pr].term || ir.insts[ir.blocks[pr].term].op != Op::CondBranch ||
        is_retreating_edge(g, pr, dst))
        return false;
    const IrInst& pt = ir.insts[ir.blocks[pr].term];
    const BlockId tk = cbranch_taken(pt.imm), fl = cbranch_fall(pt.imm);
    if (tk == fl || (tk != dst && fl != dst))
        return false;
    cond = pt.args[0];
    edge_sign = (tk == dst);
    return true;
}

// Active recursion stack for inductive Phi proofs in need_implies / need_implies_mask (B-S9).
// Reset to empty whenever crossing a retreating Phi drops any literal from `Need` so outer assumptions made under a
// stronger `Need` never leak into a weaker nested-loop `Need`.
struct NeedVis {
    uint64_t key;
    bool* hit;
    uint32_t seq; // its place among every entry the question pushed
};

bool need_implies(const IrModule& ir, const Cfg& g, const Need& n, ValueId v, bool sign, std::vector<NeedVis>& vis,
                  int depth = 0);
bool need_implies_mask(const IrModule& ir, const Cfg& g, const Need& n, ValueId m, bool sign, std::vector<NeedVis>& vis,
                       int depth = 0);

// One top-level question's answers. The walk below asks the same (value, sign) at the same depth along every path
// to it, and a condition shared by n conjunctions has 2^n paths.
//
// A walk reads the module, the need in force, its depth, and the visiting list: only where it looks a Phi up in
// the list. So an answer is kept with the Phis its walk looked up, provided none of those lookups found an entry
// that was on the list before the walk began; and it is given again only while none of those Phis is on a
// visiting list. Then every lookup the walk would make misses the entries above it, as it did the first time, and
// the walk would run the same. It is kept for its depth only, because the walk is not monotone in the depth left
// (an `if (A) return B;` that a cut-off turns off lets a later rule answer). The answers are the walk's own.
struct NeedAnswers {
    static constexpr size_t kMaxPhis = 16; // a walk that looked up more is not remembered
    struct Answer {
        bool value;
        std::vector<uint64_t> phis;
    };
    std::unordered_map<uint64_t, Answer> seen; // node | depth << 32 | sign << 38 | mask << 39 | need << 40
    std::unordered_map<uint64_t, bool> has;    // need_has: atom | sign << 38 | need << 40
    std::vector<uint64_t> live;                // the Phis on a visiting list
    uint32_t steps = 0;                        // nothing is remembered before `warm` of them
    const uint32_t warm = walk_memo_warm_steps();
    const bool check = check_walks();       // tests: walk again what is given from memory
    bool plain = false;                     // such a walk is in progress: nothing is given or kept
    uint32_t need_id = 0, next_need_id = 1; // the need in force: a retreating Phi's arms are walked under their own
    // The walk in progress.
    std::vector<uint64_t> phis; // the Phis it looked up
    bool too_many = false;
    uint32_t pushes = 0;      // entries pushed so far
    uint32_t first_hit = ~0u; // the oldest entry a lookup found

    void looked_up(uint64_t phi) {
        if (too_many || std::find(phis.begin(), phis.end(), phi) != phis.end())
            return;
        if (phis.size() == kMaxPhis)
            too_many = true;
        else
            phis.push_back(phi);
    }
};
static thread_local NeedAnswers* t_answers = nullptr;

template <class Walk> static bool need_asked(bool mask, ValueId x, bool sign, int depth, Walk&& walk) {
    NeedAnswers* a = t_answers;
    if (!a || !x || depth > 32 || a->need_id > 0xffffffu || a->plain || ++a->steps <= a->warm)
        return walk();
    const uint64_t key =
        uint64_t(x) | uint64_t(depth) << 32 | uint64_t(sign) << 38 | uint64_t(mask) << 39 | uint64_t(a->need_id) << 40;
    if (const auto it = a->seen.find(key); it != a->seen.end()) {
        const NeedAnswers::Answer& ans = it->second;
        if (std::none_of(ans.phis.begin(), ans.phis.end(), [&](uint64_t phi) {
                return std::find(a->live.begin(), a->live.end(), phi) != a->live.end();
            })) {
            if (a->check) {
                // The walk must answer the same, and find no entry that is on a list now.
                const std::vector<uint64_t> phis = a->phis;
                const bool too_many = a->too_many;
                const uint32_t first_hit = std::exchange(a->first_hit, ~0u), began = a->pushes;
                a->plain = true;
                const bool again = walk();
                a->plain = false;
                g_walk_checks.need++;
                g_walk_checks.wrong += again != ans.value || a->first_hit < began;
                a->phis = phis, a->too_many = too_many, a->first_hit = first_hit;
            }
            for (const uint64_t phi : ans.phis)
                a->looked_up(phi);
            return ans.value;
        }
    }
    std::vector<uint64_t> outer_phis;
    outer_phis.swap(a->phis);
    const bool outer_too_many = std::exchange(a->too_many, false);
    const uint32_t outer_first_hit = std::exchange(a->first_hit, ~0u);
    const uint32_t began = a->pushes;
    const bool r = walk();
    if (!a->too_many && a->first_hit >= began)
        a->seen.try_emplace(key, NeedAnswers::Answer{r, a->phis});
    // What this walk read, its caller read.
    outer_phis.swap(a->phis);
    const bool inner_too_many = std::exchange(a->too_many, outer_too_many);
    a->first_hit = std::min(a->first_hit, outer_first_hit);
    if (inner_too_many)
        a->too_many = true;
    else
        for (const uint64_t phi : outer_phis)
            a->looked_up(phi);
    return r;
}

// A Phi's arms: a retreating Phi walks them under its own (restricted) need.
struct NeedPhiArms {
    uint32_t outer_need = 0;
    explicit NeedPhiArms(bool retreating) {
        if (!t_answers)
            return;
        outer_need = t_answers->need_id;
        if (retreating)
            t_answers->need_id = t_answers->next_need_id++;
    }
    ~NeedPhiArms() {
        if (t_answers)
            t_answers->need_id = outer_need;
    }
};

// The Phi case's use of the visiting list: the lookup, and the entry while its arms are walked.
static bool need_visiting(std::vector<NeedVis>& vis, uint64_t key) {
    if (t_answers)
        t_answers->looked_up(key);
    for (size_t i = 0; i < vis.size(); i++)
        if (vis[i].key == key) {
            if (t_answers)
                t_answers->first_hit = std::min(t_answers->first_hit, vis[i].seq);
            for (size_t j = i; j < vis.size(); j++)
                *vis[j].hit = true;
            return true;
        }
    return false;
}
static void need_visit(std::vector<NeedVis>& vis, uint64_t key, bool* hit) {
    uint32_t seq = 0;
    if (t_answers) {
        seq = t_answers->pushes++;
        t_answers->live.push_back(key);
    }
    vis.push_back({key, hit, seq});
}
static void need_visited(std::vector<NeedVis>& vis) {
    if (t_answers)
        t_answers->live.pop_back(); // the lists nest: the newest entry of any of them is the newest of all
    vis.pop_back();
}

static bool need_has_plain(const IrModule& ir, const Need& n, ValueId atom, bool sign) {
    for (const auto& l : n.lits)
        if (l.sign == sign && same_lane_bit(ir, l.atom, atom))
            return true;
    return false;
}

// need_has for the need in force inside a walk.
static bool need_in_force_has(const IrModule& ir, const Need& n, ValueId atom, bool sign) {
    NeedAnswers* a = t_answers;
    if (!a || a->need_id > 0xffffffu || a->plain || a->steps <= a->warm)
        return need_has_plain(ir, n, atom, sign);
    const auto [it, fresh] = a->has.try_emplace(uint64_t(atom) | uint64_t(sign) << 38 | uint64_t(a->need_id) << 40);
    if (fresh)
        it->second = need_has_plain(ir, n, atom, sign);
    return it->second;
}

bool need_has(const IrModule& ir, const Need& n, ValueId atom, bool sign) {
    return need_has_plain(ir, n, atom, sign);
}

bool need_is_subset(const IrModule& ir, const Need& a, const Need& b) {
    for (const auto& l : a.lits)
        if (!need_has(ir, b, l.atom, l.sign))
            return false;
    return true;
}

Need need_intersect(const IrModule& ir, const Need& a, const Need& b) {
    Need out;
    out.indep_mask_any = a.indep_mask_any && b.indep_mask_any;
    out.indep_per_lane = a.indep_per_lane && b.indep_per_lane;
    for (const auto& l : a.lits)
        if (need_has(ir, b, l.atom, l.sign))
            out.lits.push_back(l);
    return out;
}

static bool need_implies_mask_walk(const IrModule& ir, const Cfg& g, const Need& n, ValueId m, bool sign,
                                   std::vector<NeedVis>& vis, int depth) {
    if (!m || depth > 32)
        return false;
    if (need_in_force_has(ir, n, m, sign))
        return true;
    const IrInst& mi = ir.insts[m];
    switch (mi.op) {
    case Op::Copy:
        return need_implies_mask(ir, g, n, mi.args[0], sign, vis, depth + 1);
    case Op::MaskConst: {
        bool c = false;
        return mask_const_bool(ir, mi.imm, c) && c == sign;
    }
    case Op::MaskFromLane:
        return need_implies(ir, g, n, mi.args[0], sign, vis, depth + 1);
    case Op::MaskNot:
        return need_implies_mask(ir, g, n, mi.args[0], !sign, vis, depth + 1);
    case Op::MaskAnd:
        if (sign)
            return need_implies_mask(ir, g, n, mi.args[0], true, vis, depth + 1) &&
                   need_implies_mask(ir, g, n, mi.args[1], true, vis, depth + 1);
        return need_implies_mask(ir, g, n, mi.args[0], false, vis, depth + 1) ||
               need_implies_mask(ir, g, n, mi.args[1], false, vis, depth + 1);
    case Op::MaskOr:
        if (!sign)
            return need_implies_mask(ir, g, n, mi.args[0], false, vis, depth + 1) &&
                   need_implies_mask(ir, g, n, mi.args[1], false, vis, depth + 1);
        return need_implies_mask(ir, g, n, mi.args[0], true, vis, depth + 1) ||
               need_implies_mask(ir, g, n, mi.args[1], true, vis, depth + 1);
    case Op::MaskXor: {
        bool c = false;
        if (const_bool_or_mask(ir, mi.args[1], c))
            return need_implies_mask(ir, g, n, mi.args[0], c ? !sign : sign, vis, depth + 1);
        if (const_bool_or_mask(ir, mi.args[0], c))
            return need_implies_mask(ir, g, n, mi.args[1], c ? !sign : sign, vis, depth + 1);
        auto match_xor_and = [&](ValueId a, ValueId b, ValueId& base, ValueId& sub) {
            const IrInst& ai = ir.insts[a];
            if (ai.op != Op::MaskAnd)
                return false;
            if (same_lane_bit(ir, ai.args[0], b)) {
                base = b, sub = ai.args[1];
                return true;
            }
            if (same_lane_bit(ir, ai.args[1], b)) {
                base = b, sub = ai.args[0];
                return true;
            }
            return false;
        };
        ValueId base = 0, sub = 0;
        if (match_xor_and(mi.args[0], mi.args[1], base, sub) || match_xor_and(mi.args[1], mi.args[0], base, sub)) {
            if (sign)
                return need_implies_mask(ir, g, n, base, true, vis, depth + 1) &&
                       need_implies_mask(ir, g, n, sub, false, vis, depth + 1);
            return need_implies_mask(ir, g, n, base, false, vis, depth + 1) ||
                   need_implies_mask(ir, g, n, sub, true, vis, depth + 1);
        }
        if (need_implies_mask(ir, g, n, mi.args[0], true, vis, depth + 1))
            return need_implies_mask(ir, g, n, mi.args[1], !sign, vis, depth + 1);
        if (need_implies_mask(ir, g, n, mi.args[1], true, vis, depth + 1))
            return need_implies_mask(ir, g, n, mi.args[0], !sign, vis, depth + 1);
        if (need_implies_mask(ir, g, n, mi.args[0], false, vis, depth + 1))
            return need_implies_mask(ir, g, n, mi.args[1], sign, vis, depth + 1);
        if (need_implies_mask(ir, g, n, mi.args[1], false, vis, depth + 1))
            return need_implies_mask(ir, g, n, mi.args[0], sign, vis, depth + 1);
        return false;
    }
    case Op::MaskAndN2:
        if (sign)
            return need_implies_mask(ir, g, n, mi.args[0], true, vis, depth + 1) &&
                   need_implies_mask(ir, g, n, mi.args[1], false, vis, depth + 1);
        return need_implies_mask(ir, g, n, mi.args[0], false, vis, depth + 1) ||
               need_implies_mask(ir, g, n, mi.args[1], true, vis, depth + 1);
    case Op::MaskSelect:
        if (need_implies(ir, g, n, mi.args[0], true, vis, depth + 1))
            return need_implies_mask(ir, g, n, mi.args[1], sign, vis, depth + 1);
        if (need_implies(ir, g, n, mi.args[0], false, vis, depth + 1))
            return need_implies_mask(ir, g, n, mi.args[2], sign, vis, depth + 1);
        return need_implies_mask(ir, g, n, mi.args[1], sign, vis, depth + 1) &&
               need_implies_mask(ir, g, n, mi.args[2], sign, vis, depth + 1);
    case Op::Phi: {
        if (mi.extra.empty())
            return false;
        const bool retreating = phi_has_retreating(g, mi);
        const NeedPhiArms arms(retreating);
        bool dropped = false;
        const Need inv = retreating ? restrict_need_to_header(ir, g, n, mi.block, dropped) : n;
        const Need& use_n = retreating ? inv : n;
        std::vector<NeedVis> fresh_vis;
        std::vector<NeedVis>& use_vis = dropped ? fresh_vis : vis;
        const uint64_t key = (uint64_t(m) << 1) | uint64_t(sign);
        if (need_visiting(use_vis, key))
            return true;
        bool arm_hit = false;
        bool any_base = false;
        need_visit(use_vis, key, &arm_hit);
        bool ok = true;
        for (size_t k = 0; ok && k + 1 < mi.extra.size(); k += 2) {
            ValueId ec = 0;
            bool es = false;
            if (fwd_cbranch_edge(ir, g, BlockId(mi.extra[k + 1]), mi.block, ec, es) &&
                need_implies(ir, g, use_n, ec, !es, use_vis, depth + 1))
                continue;
            arm_hit = false;
            if (!need_implies_mask(ir, g, use_n, mi.extra[k], sign, use_vis, depth + 1)) {
                ok = false;
                break;
            }
            if (!arm_hit)
                any_base = true;
        }
        need_visited(use_vis);
        return ok && any_base;
    }
    default:
        return false;
    }
}

static bool need_implies_walk(const IrModule& ir, const Cfg& g, const Need& n, ValueId v, bool sign,
                              std::vector<NeedVis>& vis, int depth) {
    if (!v || depth > 32)
        return false;
    if (need_in_force_has(ir, n, v, sign))
        return true;
    const IrInst& vi = ir.insts[v];
    switch (vi.op) {
    case Op::Copy:
        return need_implies(ir, g, n, vi.args[0], sign, vis, depth + 1);
    case Op::ConstBool:
        return (vi.imm != 0) == sign;
    case Op::LNot:
        return need_implies(ir, g, n, vi.args[0], !sign, vis, depth + 1);
    case Op::LAnd:
        if (sign)
            return need_implies(ir, g, n, vi.args[0], true, vis, depth + 1) &&
                   need_implies(ir, g, n, vi.args[1], true, vis, depth + 1);
        return need_implies(ir, g, n, vi.args[0], false, vis, depth + 1) ||
               need_implies(ir, g, n, vi.args[1], false, vis, depth + 1);
    case Op::LOr:
        if (!sign)
            return need_implies(ir, g, n, vi.args[0], false, vis, depth + 1) &&
                   need_implies(ir, g, n, vi.args[1], false, vis, depth + 1);
        return need_implies(ir, g, n, vi.args[0], true, vis, depth + 1) ||
               need_implies(ir, g, n, vi.args[1], true, vis, depth + 1);
    case Op::LXor: {
        bool c = false;
        if (const_bool_or_mask(ir, vi.args[1], c))
            return need_implies(ir, g, n, vi.args[0], c ? !sign : sign, vis, depth + 1);
        if (const_bool_or_mask(ir, vi.args[0], c))
            return need_implies(ir, g, n, vi.args[1], c ? !sign : sign, vis, depth + 1);
        return false;
    }
    case Op::Select:
        if (need_implies(ir, g, n, vi.args[0], true, vis, depth + 1))
            return need_implies(ir, g, n, vi.args[1], sign, vis, depth + 1);
        if (need_implies(ir, g, n, vi.args[0], false, vis, depth + 1))
            return need_implies(ir, g, n, vi.args[2], sign, vis, depth + 1);
        return need_implies(ir, g, n, vi.args[1], sign, vis, depth + 1) &&
               need_implies(ir, g, n, vi.args[2], sign, vis, depth + 1);
    case Op::MaskLaneBit:
        return need_implies_mask(ir, g, n, vi.args[0], sign, vis, depth + 1);
    case Op::MaskAny:
        if (is_per_lane_mask_any(n, vi))
            return need_implies_mask(ir, g, n, vi.args[0], sign, vis, depth + 1);
        return sign ? need_implies_mask(ir, g, n, vi.args[0], true, vis, depth + 1) : false;
    case Op::Phi: {
        if (vi.extra.empty())
            return false;
        const bool retreating = phi_has_retreating(g, vi);
        const NeedPhiArms arms(retreating);
        bool dropped = false;
        const Need inv = retreating ? restrict_need_to_header(ir, g, n, vi.block, dropped) : n;
        const Need& use_n = retreating ? inv : n;
        std::vector<NeedVis> fresh_vis;
        std::vector<NeedVis>& use_vis = dropped ? fresh_vis : vis;
        const uint64_t key = (uint64_t(v) << 1) | uint64_t(sign);
        if (need_visiting(use_vis, key))
            return true;
        bool arm_hit = false;
        bool any_base = false;
        need_visit(use_vis, key, &arm_hit);
        bool ok = true;
        for (size_t k = 0; ok && k + 1 < vi.extra.size(); k += 2) {
            ValueId ec = 0;
            bool es = false;
            if (fwd_cbranch_edge(ir, g, BlockId(vi.extra[k + 1]), vi.block, ec, es) &&
                need_implies(ir, g, use_n, ec, !es, use_vis, depth + 1))
                continue;
            arm_hit = false;
            if (!need_implies(ir, g, use_n, vi.extra[k], sign, use_vis, depth + 1)) {
                ok = false;
                break;
            }
            if (!arm_hit)
                any_base = true;
        }
        need_visited(use_vis);
        return ok && any_base;
    }
    default:
        return false;
    }
}

bool need_implies(const IrModule& ir, const Cfg& g, const Need& n, ValueId v, bool sign, std::vector<NeedVis>& vis,
                  int depth) {
    return need_asked(false, v, sign, depth, [&] { return need_implies_walk(ir, g, n, v, sign, vis, depth); });
}

bool need_implies_mask(const IrModule& ir, const Cfg& g, const Need& n, ValueId m, bool sign, std::vector<NeedVis>& vis,
                       int depth) {
    return need_asked(true, m, sign, depth, [&] { return need_implies_mask_walk(ir, g, n, m, sign, vis, depth); });
}

// A top-level question: its own visiting list and its own answers.
template <class Ask> static bool need_question(Ask&& ask) {
    NeedAnswers answers;
    NeedAnswers* const outer = std::exchange(t_answers, remember_walks() ? &answers : nullptr);
    const bool r = ask();
    t_answers = outer;
    return r;
}

bool need_implies(const IrModule& ir, const Cfg& g, const Need& n, ValueId v, bool sign) {
    std::vector<NeedVis> vis;
    return need_question([&] { return need_implies(ir, g, n, v, sign, vis, 0); });
}

bool need_implies_mask(const IrModule& ir, const Cfg& g, const Need& n, ValueId m, bool sign) {
    std::vector<NeedVis> vis;
    return need_question([&] { return need_implies_mask(ir, g, n, m, sign, vis, 0); });
}

bool need_add_lit(const IrModule& ir, const Cfg& g, Need& n, ValueId v, bool sign, int depth);
bool need_add_mask(const IrModule& ir, const Cfg& g, Need& n, ValueId m, bool sign, int depth = 0);

bool need_push_atom(const IrModule& ir, Need& n, ValueId atom, bool sign) {
    for (const auto& l : n.lits)
        if (same_lane_bit(ir, l.atom, atom))
            return l.sign == sign; // contradiction => false (empty)
    n.lits.push_back({atom, sign});
    return true;
}

bool need_add_mask(const IrModule& ir, const Cfg& g, Need& n, ValueId m, bool sign, int depth) {
    if (!m || depth > 32)
        return true;
    if (need_implies_mask(ir, g, n, m, !sign))
        return false;
    if (need_implies_mask(ir, g, n, m, sign))
        return true;
    const IrInst& mi = ir.insts[m];
    switch (mi.op) {
    case Op::Copy:
        return need_add_mask(ir, g, n, mi.args[0], sign, depth + 1);
    case Op::MaskConst: {
        bool c = false;
        if (mask_const_bool(ir, mi.imm, c))
            return c == sign;
        return need_push_atom(ir, n, m, sign);
    }
    case Op::MaskFromLane:
        return need_add_lit(ir, g, n, mi.args[0], sign, depth + 1);
    case Op::MaskNot:
        return need_add_mask(ir, g, n, mi.args[0], !sign, depth + 1);
    case Op::MaskAnd:
        if (sign)
            return need_add_mask(ir, g, n, mi.args[0], true, depth + 1) &&
                   need_add_mask(ir, g, n, mi.args[1], true, depth + 1);
        if (need_implies_mask(ir, g, n, mi.args[0], true))
            return need_add_mask(ir, g, n, mi.args[1], false, depth + 1);
        if (need_implies_mask(ir, g, n, mi.args[1], true))
            return need_add_mask(ir, g, n, mi.args[0], false, depth + 1);
        return need_push_atom(ir, n, m, false);
    case Op::MaskOr:
        if (!sign)
            return need_add_mask(ir, g, n, mi.args[0], false, depth + 1) &&
                   need_add_mask(ir, g, n, mi.args[1], false, depth + 1);
        if (need_implies_mask(ir, g, n, mi.args[0], false))
            return need_add_mask(ir, g, n, mi.args[1], true, depth + 1);
        if (need_implies_mask(ir, g, n, mi.args[1], false))
            return need_add_mask(ir, g, n, mi.args[0], true, depth + 1);
        return need_push_atom(ir, n, m, true);
    case Op::MaskXor: {
        bool c = false;
        if (const_bool_or_mask(ir, mi.args[1], c))
            return need_add_mask(ir, g, n, mi.args[0], c ? !sign : sign, depth + 1);
        if (const_bool_or_mask(ir, mi.args[0], c))
            return need_add_mask(ir, g, n, mi.args[1], c ? !sign : sign, depth + 1);
        auto match_xor_and = [&](ValueId a, ValueId b, ValueId& base, ValueId& sub) {
            const IrInst& ai = ir.insts[a];
            if (ai.op != Op::MaskAnd)
                return false;
            if (same_lane_bit(ir, ai.args[0], b)) {
                base = b, sub = ai.args[1];
                return true;
            }
            if (same_lane_bit(ir, ai.args[1], b)) {
                base = b, sub = ai.args[0];
                return true;
            }
            return false;
        };
        ValueId base = 0, sub = 0;
        if (match_xor_and(mi.args[0], mi.args[1], base, sub) || match_xor_and(mi.args[1], mi.args[0], base, sub)) {
            if (sign)
                return need_add_mask(ir, g, n, base, true, depth + 1) && need_add_mask(ir, g, n, sub, false, depth + 1);
            if (need_implies_mask(ir, g, n, base, true))
                return need_add_mask(ir, g, n, sub, true, depth + 1);
            if (need_implies_mask(ir, g, n, sub, false))
                return need_add_mask(ir, g, n, base, false, depth + 1);
            return need_push_atom(ir, n, m, false);
        }
        if (need_implies_mask(ir, g, n, mi.args[0], true))
            return need_add_mask(ir, g, n, mi.args[1], !sign, depth + 1);
        if (need_implies_mask(ir, g, n, mi.args[1], true))
            return need_add_mask(ir, g, n, mi.args[0], !sign, depth + 1);
        if (need_implies_mask(ir, g, n, mi.args[0], false))
            return need_add_mask(ir, g, n, mi.args[1], sign, depth + 1);
        if (need_implies_mask(ir, g, n, mi.args[1], false))
            return need_add_mask(ir, g, n, mi.args[0], sign, depth + 1);
        return need_push_atom(ir, n, m, sign);
    }
    case Op::MaskAndN2:
        if (sign)
            return need_add_mask(ir, g, n, mi.args[0], true, depth + 1) &&
                   need_add_mask(ir, g, n, mi.args[1], false, depth + 1);
        if (need_implies_mask(ir, g, n, mi.args[0], true))
            return need_add_mask(ir, g, n, mi.args[1], true, depth + 1);
        if (need_implies_mask(ir, g, n, mi.args[1], false))
            return need_add_mask(ir, g, n, mi.args[0], false, depth + 1);
        return need_push_atom(ir, n, m, false);
    case Op::MaskSelect: {
        if (need_implies(ir, g, n, mi.args[0], true))
            return need_add_mask(ir, g, n, mi.args[1], sign, depth + 1);
        if (need_implies(ir, g, n, mi.args[0], false))
            return need_add_mask(ir, g, n, mi.args[2], sign, depth + 1);
        bool c1 = false, c2 = false;
        const bool k1 = const_bool_or_mask(ir, mi.args[1], c1);
        const bool k2 = const_bool_or_mask(ir, mi.args[2], c2);
        if (sign) {
            if (k1 && !c1)
                return need_add_lit(ir, g, n, mi.args[0], false, depth + 1) &&
                       need_add_mask(ir, g, n, mi.args[2], true, depth + 1);
            if (k2 && !c2)
                return need_add_lit(ir, g, n, mi.args[0], true, depth + 1) &&
                       need_add_mask(ir, g, n, mi.args[1], true, depth + 1);
        }
        return need_push_atom(ir, n, m, sign);
    }
    case Op::Phi: {
        if (mi.extra.empty())
            return need_push_atom(ir, n, m, sign);
        if (phi_has_retreating(g, mi)) {
            // Monotone-shrinking mask loop Phi (e.g. waterfall exec = Phi(init, exec & ~hit)): if every retreating arm
            // is a subset of this Phi, then `phi == true` on any iteration implies `init == true` by induction.
            if (sign) {
                auto shrinks_phi = [&](ValueId v) -> bool {
                    for (int k = 0; k < 4 && v; k++) {
                        const IrInst& d = ir.insts[v];
                        if (d.op == Op::Copy) {
                            v = d.args[0];
                            continue;
                        }
                        if (d.op == Op::MaskAnd)
                            return same_lane_bit(ir, d.args[0], m) || same_lane_bit(ir, d.args[1], m);
                        if (d.op == Op::MaskAndN2)
                            return same_lane_bit(ir, d.args[0], m);
                        if (d.op == Op::MaskXor) {
                            const IrInst& a0 = ir.insts[d.args[0]];
                            const IrInst& a1 = ir.insts[d.args[1]];
                            if (same_lane_bit(ir, d.args[0], m) && a1.op == Op::MaskAnd &&
                                (same_lane_bit(ir, a1.args[0], m) || same_lane_bit(ir, a1.args[1], m)))
                                return true;
                            if (same_lane_bit(ir, d.args[1], m) && a0.op == Op::MaskAnd &&
                                (same_lane_bit(ir, a0.args[0], m) || same_lane_bit(ir, a0.args[1], m)))
                                return true;
                        }
                        break;
                    }
                    return false;
                };
                ValueId base = 0;
                bool ok_shrink = true;
                for (size_t k = 0; k + 1 < mi.extra.size(); k += 2) {
                    const ValueId v = mi.extra[k];
                    if (shrinks_phi(v))
                        continue;
                    if (!base)
                        base = v;
                    else if (!same_lane_bit(ir, base, v)) {
                        ok_shrink = false;
                        break;
                    }
                }
                if (ok_shrink && base) {
                    if (!need_push_atom(ir, n, m, true))
                        return false;
                    return need_add_mask(ir, g, n, base, true, depth + 1);
                }
            }
            return need_push_atom(ir, n, m, sign);
        }
        ValueId uniq = 0;
        bool ok = true;
        for (size_t k = 0; ok && k + 1 < mi.extra.size(); k += 2) {
            ValueId ec = 0;
            bool es = false;
            if (fwd_cbranch_edge(ir, g, BlockId(mi.extra[k + 1]), mi.block, ec, es) && need_implies(ir, g, n, ec, !es))
                continue;
            bool cb = false;
            if (sign && const_bool_or_mask(ir, mi.extra[k], cb) && !cb)
                continue;
            if (uniq && uniq != mi.extra[k]) {
                ok = false;
                break;
            }
            uniq = mi.extra[k];
        }
        if (ok && uniq)
            return need_add_mask(ir, g, n, uniq, sign, depth + 1);
        return need_push_atom(ir, n, m, sign);
    }
    default:
        return need_push_atom(ir, n, m, sign);
    }
}

bool need_add_lit(const IrModule& ir, const Cfg& g, Need& n, ValueId v, bool sign, int depth) {
    if (!v || depth > 32)
        return true;
    if (need_implies(ir, g, n, v, !sign))
        return false;
    if (need_implies(ir, g, n, v, sign))
        return true;
    const IrInst& vi = ir.insts[v];
    switch (vi.op) {
    case Op::Copy:
        return need_add_lit(ir, g, n, vi.args[0], sign, depth + 1);
    case Op::ConstBool:
        return (vi.imm != 0) == sign;
    case Op::LNot:
        return need_add_lit(ir, g, n, vi.args[0], !sign, depth + 1);
    case Op::LAnd:
        if (sign)
            return need_add_lit(ir, g, n, vi.args[0], true, depth + 1) &&
                   need_add_lit(ir, g, n, vi.args[1], true, depth + 1);
        if (need_implies(ir, g, n, vi.args[0], true))
            return need_add_lit(ir, g, n, vi.args[1], false, depth + 1);
        if (need_implies(ir, g, n, vi.args[1], true))
            return need_add_lit(ir, g, n, vi.args[0], false, depth + 1);
        return need_push_atom(ir, n, v, false);
    case Op::LOr:
        if (!sign)
            return need_add_lit(ir, g, n, vi.args[0], false, depth + 1) &&
                   need_add_lit(ir, g, n, vi.args[1], false, depth + 1);
        if (need_implies(ir, g, n, vi.args[0], false))
            return need_add_lit(ir, g, n, vi.args[1], true, depth + 1);
        if (need_implies(ir, g, n, vi.args[1], false))
            return need_add_lit(ir, g, n, vi.args[0], true, depth + 1);
        return need_push_atom(ir, n, v, true);
    case Op::LXor: {
        bool c = false;
        if (const_bool_or_mask(ir, vi.args[1], c))
            return need_add_lit(ir, g, n, vi.args[0], c ? !sign : sign, depth + 1);
        if (const_bool_or_mask(ir, vi.args[0], c))
            return need_add_lit(ir, g, n, vi.args[1], c ? !sign : sign, depth + 1);
        return need_push_atom(ir, n, v, sign);
    }
    case Op::MaskLaneBit:
        return need_add_mask(ir, g, n, vi.args[0], sign, depth + 1);
    case Op::MaskAny:
        if (!sign || is_per_lane_mask_any(n, vi))
            return need_add_mask(ir, g, n, vi.args[0], sign, depth + 1);
        return need_push_atom(ir, n, v, true);
    case Op::Select: {
        if (need_implies(ir, g, n, vi.args[0], true))
            return need_add_lit(ir, g, n, vi.args[1], sign, depth + 1);
        if (need_implies(ir, g, n, vi.args[0], false))
            return need_add_lit(ir, g, n, vi.args[2], sign, depth + 1);
        bool c1 = false, c2 = false;
        const bool k1 = const_bool_or_mask(ir, vi.args[1], c1);
        const bool k2 = const_bool_or_mask(ir, vi.args[2], c2);
        if (sign) {
            if (k1 && !c1)
                return need_add_lit(ir, g, n, vi.args[0], false, depth + 1) &&
                       need_add_lit(ir, g, n, vi.args[2], true, depth + 1);
            if (k2 && !c2)
                return need_add_lit(ir, g, n, vi.args[0], true, depth + 1) &&
                       need_add_lit(ir, g, n, vi.args[1], true, depth + 1);
        }
        return need_push_atom(ir, n, v, sign);
    }
    case Op::Phi: {
        if (vi.extra.empty() || phi_has_retreating(g, vi))
            return need_push_atom(ir, n, v, sign);
        ValueId uniq = 0;
        bool ok = true;
        for (size_t k = 0; ok && k + 1 < vi.extra.size(); k += 2) {
            ValueId ec = 0;
            bool es = false;
            if (fwd_cbranch_edge(ir, g, BlockId(vi.extra[k + 1]), vi.block, ec, es) && need_implies(ir, g, n, ec, !es))
                continue;
            bool cb = false;
            if (sign && const_bool_or_mask(ir, vi.extra[k], cb) && !cb)
                continue;
            if (uniq && uniq != vi.extra[k]) {
                ok = false;
                break;
            }
            uniq = vi.extra[k];
        }
        if (ok && uniq)
            return need_add_lit(ir, g, n, uniq, sign, depth + 1);
        return need_push_atom(ir, n, v, sign);
    }
    default:
        return need_push_atom(ir, n, v, sign);
    }
}

bool is_loaded_sampler_op(const IrModule& ir, const IrInst& d) {
    switch (d.op) {
    case Op::Extract: {
        if (!d.args[0] || d.args[0] >= ir.insts.size())
            return false;
        switch (ir.insts[d.args[0]].op) {
        case Op::SLoad:
        case Op::SBufferLoad:
        case Op::UboLoad:
        case Op::BufLoad:
        case Op::BufLoadFmt:
        case Op::GlobalLoad:
        case Op::LdsRead:
        case Op::LowLdsLoad:
        case Op::LowMemLoad:
        case Op::LowCodeLoad:
        case Op::LowBlockLoad:
        case Op::LowGuardedLoad:
        case Op::LowLimitLoad:
        case Op::LowBufLoad:
        case Op::LowBufLoadFmt:
        case Op::LowCbvLoad:
        case Op::LowSsboLoad:
        case Op::LowSlotLoad:
        case Op::LowFmtLoadFn:
        case Op::LowFmtLoadConst:
        case Op::LowTexelLoad:
        case Op::LowMerge: // of an access's two ways (lower_buf.cpp): loads both
        case Op::ImgLoad:
        case Op::ImgSample:
            return true;
        default:
            return false;
        }
    }
    case Op::Entry:
        return EntryKind(d.imm & 0xffu) != EntryKind::ComputeTestVgpr;
    case Op::Param: // pass_outline never parameterizes literal sampler constants, so Param sampler words are loaded
        return true;
    default:
        return false;
    }
}

bool sampler_word(const IrModule& ir, const Cfg& g, ValueId v, std::vector<uint32_t>& lits, bool& loaded,
                  std::vector<SamplerFrame>& stack, const Need& need, uint32_t& budget) {
    if (budget == 0)
        return false;
    const IrInst& d = ir.insts[v];
    if (uint32_t c = 0; const_u32(ir, v, c)) {
        if (std::find(lits.begin(), lits.end(), c) == lits.end())
            lits.push_back(c);
        return true;
    }
    Need cur_need = need;
    if (d.op == Op::Phi && phi_has_retreating(g, d)) {
        bool dropped = false;
        cur_need = restrict_need_to_header(ir, g, cur_need, d.block, dropped);
    }
    // Check recursion stack from innermost frame outward (R3-2): skip only if an active frame for `v` already has a
    // subset of `cur_need` (exploring a superset of paths). Otherwise intersect to a strictly smaller `Need` and
    // revisit so weaker facts from a loop back edge can reach arms pruned on the first visit.
    for (auto it = stack.rbegin(); it != stack.rend(); ++it) {
        if (it->v == v) {
            if (need_is_subset(ir, it->need, cur_need))
                return true;
            cur_need = need_intersect(ir, it->need, cur_need);
            break;
        }
    }
    budget--;
    stack.push_back({v, cur_need});
    auto leave = [&](bool ok) {
        stack.pop_back();
        return ok;
    };
    switch (d.op) {
    case Op::Copy:
        return leave(sampler_word(ir, g, d.args[0], lits, loaded, stack, cur_need, budget));
    case Op::Bitcast:
        if ((d.ty == Ty::U32 && ir.insts[d.args[0]].ty == Ty::F32) ||
            (d.ty == Ty::F32 && ir.insts[d.args[0]].ty == Ty::U32))
            return leave(sampler_word(ir, g, d.args[0], lits, loaded, stack, cur_need, budget));
        return leave(false);
    case Op::LaneSelect:
    case Op::Select: {
        Need nt = cur_need;
        if (need_add_lit(ir, g, nt, d.args[0], true) &&
            !sampler_word(ir, g, d.args[1], lits, loaded, stack, nt, budget))
            return leave(false);
        Need nf = cur_need;
        if (need_add_lit(ir, g, nf, d.args[0], false) &&
            !sampler_word(ir, g, d.args[2], lits, loaded, stack, nf, budget))
            return leave(false);
        return leave(true);
    }
    case Op::Phi: {
        for (size_t k = 0; k < d.extra.size(); k += 2) {
            Need ne = cur_need;
            const BlockId pred = BlockId(d.extra[k + 1]);
            if (!is_retreating_edge(g, pred, d.block)) {
                // Collect dominating single-pred CondBranch guards along pred's dominator chain below d.block's
                // dominators, plus the pred -> d.block edge itself, outer-to-inner. Any lane arriving at d.block via
                // forward edge pred -> d.block traversed pred and every single-pred guard dominating pred.
                std::vector<std::pair<ValueId, bool>> arm_guards;
                ValueId ec = 0;
                bool es = false;
                if (fwd_cbranch_edge(ir, g, pred, d.block, ec, es))
                    arm_guards.push_back({ec, es});
                if (ne.indep_mask_any || ne.indep_per_lane) {
                    for (BlockId cur = pred; cur < ir.blocks.size() && cur < g.blocks.size();) {
                        if (cur == d.block || g.dominates(cur, d.block))
                            break;
                        if (ir.blocks[cur].preds.size() == 1) {
                            const BlockId pb = ir.blocks[cur].preds[0];
                            if (fwd_cbranch_edge(ir, g, pb, cur, ec, es))
                                arm_guards.push_back({ec, es});
                        }
                        const BlockId idom = g.blocks[cur].idom;
                        if (idom == cur || idom >= ir.blocks.size())
                            break;
                        cur = idom;
                    }
                }
                bool feasible = true;
                for (auto it = arm_guards.rbegin(); feasible && it != arm_guards.rend(); ++it)
                    feasible = need_add_lit(ir, g, ne, it->first, it->second);
                if (!feasible)
                    continue; // no lane needing a sampler can take this forward edge
            }
            if (!sampler_word(ir, g, d.extra[k], lits, loaded, stack, ne, budget))
                return leave(false);
        }
        return leave(true);
    }
    case Op::ReadFirstLane:
        return leave(sampler_word(ir, g, d.args[0], lits, loaded, stack, cur_need, budget));
    case Op::Extract:
    case Op::Entry:
    case Op::Param:
        if (is_loaded_sampler_op(ir, d)) {
            loaded = true;
            return leave(true);
        }
        return leave(false);
    case Op::ReadLane: { // a word spilled to a lane of a vector register and read back: the words written there
        uint32_t n = 0;
        if (!ir.is_const32(d.args[1], n))
            return leave(false);
        n &= uint32_t(ir.wave - 1);
        std::vector<ValueId> writes, work{d.args[0]};
        std::vector<ValueId> back;
        while (!work.empty()) { // back through the register's values (spv_wave.cpp's quad_spill_var's chain)
            const ValueId x = work.back();
            work.pop_back();
            if (!x || std::find(back.begin(), back.end(), x) != back.end())
                continue;
            back.push_back(x);
            const IrInst& w = ir.insts[x];
            uint32_t wn = 0;
            if (w.op == Op::WriteLane && ir.is_const32(w.args[2], wn) && (wn & uint32_t(ir.wave - 1)) == n)
                writes.push_back(w.args[1]);
            else if (w.op == Op::WriteLane || w.op == Op::Copy)
                work.push_back(w.args[0]);
            else if (w.op == Op::LaneSelect)
                work.push_back(w.args[2]);
            else if (w.op == Op::Phi)
                for (size_t k = 0; k < w.extra.size(); k += 2)
                    work.push_back(w.extra[k]);
            else
                return leave(false); // a lane the program never wrote, or a register made otherwise
        }
        if (writes.empty())
            return leave(false);
        Need empty;
        empty.indep_mask_any = need.indep_mask_any;
        empty.indep_per_lane = need.indep_per_lane;
        for (ValueId w : writes)
            if (!sampler_word(ir, g, w, lits, loaded, stack, empty, budget))
                return leave(false);
        return leave(true);
    }
    default:
        return leave(false);
    }
}

// Returns the Cfg owning `blk` (the main function's Cfg, or an outlined helper's Cfg if `blk` lives inside one).
const Cfg& active_cfg_for(const WordScope& sc, BlockId blk) {
    if (blk < sc.main.blocks.size() && sc.main.blocks[blk].rpo != ~0u)
        return sc.main;
    for (const OutlinedFn& fn : sc.ir.outlined) {
        if (blk < fn.cfg.blocks.size() && fn.cfg.blocks[blk].rpo != ~0u)
            return fn.cfg;
    }
    return sc.main;
}

// Builds the covering-predicate `Need` active at `ins` from dominating single-pred CondBranch guards and `ins.args[0]`.
// Returns false if the combined guards are statically contradictory (no active lane can reach `ins`).
bool build_init_need(const WordScope& sc, const Cfg& g, const IrInst& ins, Need& init_need,
                     std::vector<std::pair<ValueId, bool>>& dom_guards) {
    const IrModule& ir = sc.ir;
    init_need.indep_mask_any = (sc.independent && !sc.quad_model);
    init_need.indep_per_lane = sc.independent;
    dom_guards.clear();
    if (ins.block < ir.blocks.size() && ins.block < g.blocks.size() && g.blocks[ins.block].rpo != ~0u) {
        for (BlockId cur = ins.block; cur < ir.blocks.size() && cur < g.blocks.size();) {
            if (ir.blocks[cur].preds.size() == 1) {
                const BlockId pb = ir.blocks[cur].preds[0];
                if (pb < ir.blocks.size() && ir.blocks[pb].term && ir.insts[ir.blocks[pb].term].op == Op::CondBranch) {
                    const IrInst& pt = ir.insts[ir.blocks[pb].term];
                    const BlockId tk = cbranch_taken(pt.imm), fl = cbranch_fall(pt.imm);
                    if (tk != fl && (tk == cur || fl == cur))
                        dom_guards.push_back({pt.args[0], tk == cur});
                }
            }
            const BlockId idom = g.blocks[cur].idom;
            if (idom == cur || idom >= ir.blocks.size())
                break;
            cur = idom;
        }
    }
    bool live = true;
    for (auto it = dom_guards.rbegin(); live && it != dom_guards.rend(); ++it)
        live = need_add_lit(ir, g, init_need, it->first, it->second);
    if (live && ins.args[0])
        live = need_add_lit(ir, g, init_need, ins.args[0], true);
    return live;
}

// --- Static image-class & descriptor-field lattice propagation (spv_image_class.h) -------------------------------

} // namespace xlat::ir::image
