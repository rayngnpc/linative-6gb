// Whether one invocation a lane (WaveMode::Independent) computes what the console's wave computes: the dataflow a
// stage's wave-mode rule rests on (wave_mode_mesh.cpp; shared so the vertex-launched stages use the same one).
//
// Each value has a class: U (the same in every lane of the group), W (the same in every lane of a wave), V (may differ
// between lanes). An invocation computes what its console lane computes as long as it takes its
// wave's path. A branch on a condition of class W or below it takes with its wave. A branch on "any lane of mask m on"
// with m of class V:
// - is taken with the wave where every invocation present there has m's bit set or every one has it clear, and m has
//   no bit outside the invocations present (present-uniform: m within the present mask and uniform over it);
// - otherwise is lane-dependent: an invocation whose bit is clear takes the skip side, where its console lane rides
//   along masked. That is exact when the skip side is the branch's join (its immediate post-dominator); every write
//   and lane-local effect on the other side is under an exec within m (a masked lane is untouched by it on the console
//   too); and every value the join reads from the other side is, for a lane whose bit is clear, its value from before
//   the branch (the old value of a masked write). A loop whose exit is lane-dependent is not shown (the lanes leave on
//   different iterations; a scalar the loop leaves behind is its last iteration's on the console).
// A first-lane read is exact where its source is of class W or below, or of class W or below over the lanes of its exec
// while only such lanes are present. Any other cross-lane operation, and a lane mask read as data, is not shown.
// What acts for the whole wave inside a lane-dependent branch (a message, a barrier, a scalar store) is the stage's to
// show: run_form() leaves those to it.
#pragma once

#include "spv_emit.h"

#include <algorithm>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xlat::ir {

// Compact open-addressed map for non-zero uint64_t keys (0 = empty, ~0ull = tombstone).
// Avoids per-entry heap allocations in LaneForm's hot memo tables.
template <class V> struct FlatU64Map {
    static constexpr uint64_t kEmpty = 0;
    static constexpr uint64_t kTomb = ~0ull;
    std::vector<uint64_t> keys;
    std::vector<V> vals;
    size_t used = 0;  // live + tombstones
    size_t count = 0; // live entries

    static uint64_t mix(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        return x;
    }
    void clear() {
        if (used == 0)
            return;
        if (keys.size() > 1024 && count < 64) {
            keys.assign(64, kEmpty);
            vals.assign(64, V{});
        } else {
            std::fill(keys.begin(), keys.end(), kEmpty);
        }
        used = 0;
        count = 0;
    }
    void rehash(size_t new_cap) {
        std::vector<uint64_t> ok = std::move(keys);
        std::vector<V> ov = std::move(vals);
        keys.assign(new_cap, kEmpty);
        vals.assign(new_cap, V{});
        used = 0;
        count = 0;
        const size_t mask = new_cap - 1;
        for (size_t i = 0; i < ok.size(); i++) {
            const uint64_t k = ok[i];
            if (k == kEmpty || k == kTomb)
                continue;
            size_t pos = size_t(mix(k)) & mask;
            while (keys[pos] != kEmpty)
                pos = (pos + 1) & mask;
            keys[pos] = k;
            vals[pos] = ov[i];
            used++;
            count++;
        }
    }
    V* find(uint64_t k) {
        if (count == 0)
            return nullptr;
        const size_t mask = keys.size() - 1;
        size_t pos = size_t(mix(k)) & mask;
        for (;;) {
            const uint64_t cur = keys[pos];
            if (cur == k)
                return &vals[pos];
            if (cur == kEmpty)
                return nullptr;
            pos = (pos + 1) & mask;
        }
    }
    V& operator[](uint64_t k) {
        if (keys.empty() || (used + 1) * 10 >= keys.size() * 7) {
            size_t cap = keys.empty() ? 64 : keys.size();
            if (count * 10 >= cap * 5)
                cap *= 2;
            rehash(cap);
        }
        const size_t mask = keys.size() - 1;
        size_t pos = size_t(mix(k)) & mask;
        size_t first_tomb = ~size_t(0);
        for (;;) {
            const uint64_t cur = keys[pos];
            if (cur == k)
                return vals[pos];
            if (cur == kEmpty) {
                if (first_tomb != ~size_t(0))
                    pos = first_tomb;
                else
                    used++;
                keys[pos] = k;
                vals[pos] = V{};
                count++;
                return vals[pos];
            }
            if (cur == kTomb && first_tomb == ~size_t(0))
                first_tomb = pos;
            pos = (pos + 1) & mask;
        }
    }
    void erase(uint64_t k) {
        if (count == 0)
            return;
        const size_t mask = keys.size() - 1;
        size_t pos = size_t(mix(k)) & mask;
        for (;;) {
            const uint64_t cur = keys[pos];
            if (cur == k) {
                keys[pos] = kTomb;
                count--;
                return;
            }
            if (cur == kEmpty)
                return;
            pos = (pos + 1) & mask;
        }
    }
};

struct LaneForm {
    enum : uint8_t { C_U = 0, C_W = 2, C_H = 3, C_V = 4, C_NONE = 0xff };

    const IrModule& ir;
    bool half_mode = false; // true only in two-halves re-proof (enables C_H half-uniform class & skip-guard presence)
    std::vector<uint8_t> live, cls, sync, floor, non_gu, non_wu; // non_gu: group-divergent; non_wu: wave-divergent
    std::vector<uint32_t> ipdom, idom;
    std::vector<uint32_t> dom_in, dom_out; // Euler tour timestamps over idom tree for O(1) dominates()
    std::vector<ValueId> presence;    // per block: the mask whose bit every invocation present there has (0: all lanes)
    std::vector<ValueId> presence_by; // per block: the vote (any lane on) of the branch that set its presence
    // the votes whose presence a first-lane read or a branch (the second) was shown by
    std::vector<std::pair<ValueId, ValueId>> presence_relied;
    bool stores = false, lds = false;
    // the compute test shell's write-back of the state is read (false: a stage whose test compares only what the
    // program writes out)
    bool shell_returns_live = true;
    std::string why; // the first reason the independent form is not shown
    ValueId why_at = 0;

    explicit LaneForm(const IrModule& m) : ir(m) {}
    virtual ~LaneForm() = default;

    // The stage's launch values: a launch value's class.
    virtual uint8_t entry_class(const IrInst& i) const {
        return i.scope >= Scope::Workgroup ? C_U : i.scope == Scope::ConsoleWave ? C_W : C_V;
    }
    // A load no store of the program can change (its resource read-only in the draw: mem_slots.h); it keeps its
    // operands' class when the program stores.
    virtual bool load_unchanged(ValueId load) const {
        (void)load;
        return false;
    }

    // Pairs a stage shows (ir-lds's active-lane uniformity, today's convergent_uniform.cpp): v -> e, v the same in
    // every lane whose bit of e is set (e = the full launch mask: in every lane). Read only where lane_form asks about
    // the lanes of a mask p within e: a first-lane read's source over its exec (under), a vote's mask over the lanes
    // present (uniform_over). Never as a class: a value the same over e may differ outside it.
    std::unordered_map<ValueId, ValueId> uniform_on;
    bool given_on(ValueId v, ValueId p);

    // Classes, lane-dependent branches, first-lane reads, votes and cross-lane operations.
    void run_form();
    void run_round();

    const IrInst& I(ValueId v) const { return ir.insts[v]; }
    uint32_t nb() const { return uint32_t(ir.blocks.size()); }
    bool is_entry(ValueId v, EntryKind k) const { return I(v).op == Op::Entry && entry_kind(I(v).imm) == k; }
    bool is_vote(ValueId v) const { return I(v).op == Op::MaskAny && cls[I(v).args[0]] == C_V; }
    // Every live value, Phis and terminators included, in reverse post-order.
    template <class F> void each_live(F&& f) {
        for (BlockId b : ir.rpo) {
            const IrBlock& B = ir.blocks[b];
            if (B.dead)
                continue;
            for (ValueId id : B.phis)
                if (live[id] && !(I(id).flags & IF_Dead))
                    f(id);
            for (ValueId id : B.body)
                if (live[id] && !(I(id).flags & IF_Dead))
                    f(id);
            if (B.term)
                f(B.term);
        }
    }
    // Every operand of `u` (a Phi's values only).
    template <class F> static void operands(const IrInst& u, F&& f) {
        if (u.op == Op::Phi) {
            for (size_t k = 0; k < u.extra.size(); k += 2)
                f(u.extra[k], k);
            return;
        }
        for (int k = 0; k < 4; k++)
            if (u.args[k])
                f(u.args[k], size_t(k));
        for (size_t k = 0; k < u.extra.size(); k++)
            if (u.extra[k])
                f(u.extra[k], 4 + k);
    }

    // Not shown for the one-lane form: `at`, the decision being made in block `decided_in` (default: at's).
    void not_independent(ValueId at, const std::string& w, BlockId decided_in = BlockId(~0u));
    struct Failure {
        ValueId at;
        BlockId in;
        std::string why;
    };
    std::vector<Failure> failures; // every one, in the order found
    // Through copies and writes under exec -1.
    ValueId plain(ValueId v) const;
    // The value of an expression of constants (the lifter leaves s_bfe's fields as ones without the fold pass).
    bool constant(ValueId v, uint32_t& r, int depth = 0) const;
    bool dominates(BlockId a, BlockId b) const;
    // Every live user of `v` is a branch.
    bool feeds_branch_only(ValueId v);
    // A lane's bit that is set in every lane (a write under exec -1, as the lifter leaves it without the fold pass).
    bool always_on(ValueId eb) const;
    bool full_launch_mask(ValueId e) const;
    // One value's class from its operands' (the Phis' from sync too).
    uint8_t transfer(ValueId id);
    // Blocks reachable from `from` without passing `stop`.
    std::vector<BlockId> region(BlockId from, uint32_t stop) const;
    void classes();
    bool same(ValueId a, ValueId b);
    bool within(ValueId e, ValueId m);
    bool bit_equal(ValueId c, ValueId m, int depth = 0);
    bool excludes(ValueId e, ValueId b, int depth = 0);
    bool excludes_impl(ValueId e, ValueId b, int depth, bool& hit_cap);
    FlatU64Map<uint8_t> bit_memo;
    FlatU64Map<uint8_t> excludes_memo;
    // Within m, or within what m is in a wave that takes its branch (a factor of class W or below is set in every lane
    // there: m without it).
    bool within_branch(ValueId e, ValueId m);
    // The own bit of mask or boolean x is the same in every invocation whose bit of p is set.
    bool uniform_over(ValueId x, ValueId p, int depth = 0);
    bool uniform_over_impl(ValueId x, ValueId p, int depth, bool& hit_cap);
    uint8_t under(ValueId v, ValueId e, int depth = 0);
    bool phi_by_wave(ValueId v) const;
    bool masked_to(ValueId v, ValueId vb, ValueId m, const std::vector<uint8_t>& in_r);
    // True when block `x` (or edge `from -> to`) is only reachable on lanes whose bit of `m` is set,
    // via a dominating single-pred / direct `IF_ExecBranchLifted` CondBranch edge inside `in_r`.
    bool block_masked_by_lifted(BlockId x, ValueId m, const std::vector<uint8_t>& in_r, BlockId exec_at = BlockId(~0u));
    bool edge_masked_by_lifted(BlockId from, BlockId to, ValueId m, const std::vector<uint8_t>& in_r,
                               BlockId exec_at = BlockId(~0u));
    // The none side of every branch on "any lane of m on": a wave takes it only with m clear in every lane.
    // The branches whose condition differs between lanes, outermost first.
    void branches();
    bool bare_return(BlockId x) const;
    bool masked_exec(ValueId e, ValueId m, BlockId at = BlockId(~0u), int depth = 0);
    // while a lane-dependent branch (not a loop's exit) is checked: its region, and the branch's block; a Phi there
    // takes only the edges a path from the branch may take before its join
    const std::vector<uint8_t>* region_only = nullptr;
    BlockId region_from = BlockId(~0u);
    bool from_region(BlockId from, const std::vector<uint8_t>& in_r) const;
    BlockId loop_exit_at = 0;             // while a loop's exit is checked: its block
    std::vector<uint8_t> loop_after_exit; // and per block: 1 where a round has passed the exit test (or not known)
    bool masked_in_loop = false;          // masked_to may take the loop's exec (before the exit test)
    bool masked_loop_any_q = false;       // masked_to may take any loop_execs q regardless of block
    bool unsettled = false;               // classes() did not reach its fixed point (never expected)
    void loop_exit(BlockId b, ValueId m, uint32_t J, const std::vector<BlockId>& r, const std::vector<uint8_t>& in_r,
                   std::vector<uint8_t>& loop_exit_done);
    struct ShownBranch {
        BlockId b;
        ValueId vote; // Op::MaskAny feeding b's terminator
        std::vector<BlockId> arm;
    };
    struct ShownLoop {
        std::vector<BlockId> exit_blks;
        std::vector<ValueId> exit_votes; // Op::MaskAny feeding each exit's terminator
        std::vector<BlockId> body;
    };
    struct SkipGuard {
        BlockId b;
        ValueId vote; // Op::MaskAny (direct or conjunct in LAnd) guarding arm
        ValueId mask; // I(vote).args[0]
        std::vector<BlockId> arm;
        uint32_t join;
    };
    std::vector<ValueId> loop_execs; // while a loop's exit is checked: its execs
    std::unordered_set<BlockId>
        shown_loops; // the exits of lane-dependent loops shown (their values keep their classes)
    std::unordered_set<BlockId>
        shown_uniform; // present-uniform branches (their join/loop classes stay C_W, while non_gu stays set)
    std::unordered_set<ValueId> presence_reads; // ReadFirstLane ops proven via presence[] (cls[src] > C_W)
    std::vector<ShownBranch> shown_branches;    // non-loop lane-dependent branches shown in the last round
    std::vector<ShownLoop> shown_loop_infos;    // lane-dependent loops shown in the last round
    std::vector<SkipGuard> skip_guards;         // half_mode only: skip-guard branches (direct or LAnd(p, vote))

    // The wave-wide form on 32-lane subgroups reads these: half_form.h.

    enum : uint8_t { W_BUSY = 1, W_YES, W_NO };
    // within/masked_to take a pair met again while in progress as holding (a cycle of Phis): a result derived inside a
    // query still in progress is provisional until it finishes, and dropped if that one turns out false
    std::vector<std::pair<FlatU64Map<uint8_t>*, uint64_t>> provisional;
    int depth_ = 0;
    FlatU64Map<uint8_t> same_memo;
    FlatU64Map<uint8_t> within_memo, under_memo, masked_memo, uniform_over_memo; // masked_memo: per branch
    // Cached live-use tables built once per run_form() (live[] is invariant across run_round() iterations).
    std::vector<uint8_t> non_branch_user;
    std::vector<std::vector<ValueId>> live_users_cache;
    // Per-round sound pruning for under(v, e): 0 means under(v, e) is proven == C_V for every mask e.
    std::vector<uint8_t> can_narrow_under;
    bool can_narrow_ready = false;
    void ensure_live_users();
    void compute_can_narrow_under();
};

// The census of a stage's pairs (uniform_on): the failures they remove, and for each pair those it alone removes.
std::string
lane_pair_census(const std::unordered_map<ValueId, ValueId>& pairs,
                 const std::function<std::vector<LaneForm::Failure>(const std::unordered_map<ValueId, ValueId>&)>& run,
                 const IrModule& ir);

namespace lane {
bool is_cross_lane(Op op);            // a cross-lane operation or a lane mask read as data
bool is_store(Op op);                 // a store or an atomic to memory or an image
bool has_effect(const IrInst& i);     // a lane-local effect (a store, an export, a shared write)
ValueId effect_exec(const IrInst& i); // its exec operand (B1)
} // namespace lane

} // namespace xlat::ir
