#include "gfx/rtx_compat.h"
#include "gfx/translator/src/spirv.h"

namespace host::gfx::rtx_compat {
namespace {
using namespace xlat::spv;
using Word = uint32_t;
using Inst = const Word*;

// Only the definitions followed below are indexed. Reject unexpected arities
// before following operands. The provider owns and validates the input module.
struct Loop {
    std::vector<Inst> defs;
    std::vector<Inst> votes, ballots;

    bool index(const std::vector<Word>& words) {
        if (words.size() < 5 || words[0] != 0x07230203 || !words[3] || words[3] > 65535)
            return false;
        defs.resize(words[3]);
        for (size_t i = 5; i < words.size();) {
            Inst p = words.data() + i;
            const Word n = p[0] >> 16, op = p[0] & 65535;
            if (!n || n > words.size() - i)
                return false;
            if (((op == OpLogicalAnd || op == OpLogicalOr || op == OpIAdd || op == OpIEqual ||
                  op == OpINotEqual || op == OpUGreaterThan || op == OpBitwiseAnd ||
                  op == OpShiftRightLogical || op == OpBitwiseOr) && n == 5) ||
                (op == OpLogicalNot && n == 4) || (op == OpConstant && (n == 4 || n == 5)) ||
                (op == OpSelect && n == 6) || (op == OpPhi && n == 7)) {
                if (p[2] >= defs.size() || defs[p[2]])
                    return false;
                defs[p[2]] = p;
            }
            if (op == OpGroupNonUniformAny && n == 5)
                votes.push_back(p);
            if (op == OpGroupNonUniformBallot && n == 5)
                ballots.push_back(p);
            i += n;
        }
        return true;
    }
    Inst get(Word id, Op opcode) const {
        Inst p = id < defs.size() ? defs[id] : nullptr;
        return p && (p[0] & 65535) == opcode ? p : nullptr;
    }
    bool literal(Word id, Word value) const {
        const auto p = get(id, OpConstant);
        return p && p[3] == value && ((p[0] >> 16) == 4 || p[4] == 0);
    }
    static bool same_inputs(Inst a, Inst b) { return a[4] == b[4] && a[6] == b[6]; }

    struct Change {
        Inst vote_input{};
        Word next{}, limit{}, keep{}, zero{}, hit{};
    };

    Change water(Inst result, Inst live, Word stop) const {
        // The shader votes on the reconstructed lane bit of the split-wave
        // ballot. The per-lane mask enters with the ballot's source predicate.
        // Both drop the same stopped lanes, so the latch is exactly
        // live && next <= last && hit == 0. Keep the inclusive guest limit.
        const auto either = get(stop, OpLogicalOr);
        if (!either) return {};
        const auto hit = get(either[3], OpLogicalAnd), over = get(either[4], OpLogicalAnd);
        if (!hit || !over || hit[3] != over[3]) return {};
        const auto active = get(hit[3], OpPhi), neq = get(hit[4], OpINotEqual), gt = get(over[4], OpUGreaterThan);
        if (!active || !same_inputs(active, live) || !neq || !literal(neq[3], 0) || !gt) return {};
        const auto inc = get(gt[3], OpIAdd), bound = get(gt[4], OpSelect);
        if (!inc || !literal(inc[4], 1) || !bound || bound[3] != active[3] || !literal(bound[5], 0)) return {};
        const auto counter = get(inc[3], OpPhi);
        if (!counter || counter[5] != inc[2] || !literal(counter[3], 0) || !same_inputs(counter, live)) return {};
        const auto lane = get(live[3], OpINotEqual);
        if (!lane || !literal(lane[4], 0)) return {};
        const auto bit = get(lane[3], OpBitwiseAnd);
        if (!bit || !literal(bit[4], 1)) return {};
        const auto shifted = get(bit[3], OpShiftRightLogical);
        if (!shifted || !get(shifted[3], OpBitwiseOr)) return {};
        bool ballot = false;
        for (auto b : ballots)
            if (b[4] == active[3] && b < shifted) ballot = true;
        if (!ballot) return {};
        const auto tail = get(active[5], OpPhi);
        const auto update = tail ? get(tail[5], OpLogicalAnd) : nullptr;
        if (!update || update[3] != active[2]) return {};
        const auto next = get(update[4], OpLogicalAnd);
        if (!next) return {};
        const auto prior = get(next[3], OpPhi), inv = get(next[4], OpLogicalNot);
        if (!prior || !inv || !same_inputs(prior, live) || prior[3] != active[3] || prior[5] != next[2]) return {};
        const auto stopped = get(inv[3], OpLogicalAnd);
        if (!stopped || stopped[3] != active[2] || stopped[4] != stop) return {};
        return {result, inc[2], bound[2], 0, neq[3], neq[4]};
    }

    Change match(Word id, uint64_t program) const {
        const auto result = get(id, OpLogicalAnd);
        if (!result)
            return {};
        const auto live = get(result[3], OpPhi), neg = get(result[4], OpLogicalNot);
        if (!live || !neg || live[5] != id)
            return {};
        const auto done = get(neg[3], OpLogicalAnd);
        if (!done)
            return {};
        const auto mask = get(done[3], OpPhi);
        if (!mask || !same_inputs(live, mask))
            return {};
        if (program != vehicle_lights) {
            // L and M enter with the same mask. L' = L && !(M && !keep),
            // M' = M && L' on the taken backedge. Thus L implies M on every
            // iteration and the vote can use L && keep directly.
            const auto tail = get(mask[5], OpPhi);
            if (!tail || mask[3] != live[3])
                return {};
            const auto update = get(tail[5], OpLogicalAnd);
            if (!update || update[3] != mask[2] || update[4] != id)
                return {};
            if (program == water_tiles) return water(result, live, done[4]);
            const auto stop = get(done[4], OpLogicalNot);
            if (!stop) return {};
            return {result, 0, 0, stop[3]};
        }
        // Here each live lane starts with a nonzero count. Its counter
        // increments from zero by one. Test the next counter directly against
        // that lane's bound rather than carrying a second copy of the exit mask.
        const auto eq = get(done[4], OpIEqual), entry = get(mask[3], OpLogicalAnd);
        if (!eq || !entry)
            return {};
        const auto inc = get(eq[3], OpIAdd), positive = get(entry[4], OpINotEqual);
        if (!inc || !literal(inc[4], 1) || !positive || !literal(positive[3], 0) || positive[4] != eq[4])
            return {};
        const auto counter = get(inc[3], OpPhi);
        if (!counter || !literal(counter[3], 0) || counter[5] != inc[2] || !same_inputs(counter, live))
            return {};
        return {result, inc[2], eq[4], 0};
    }
};
} // namespace

bool simplify_vote(uint64_t program, std::vector<uint32_t>& words) {
    if (!has_vote_fix(program))
        return false;
    Loop loop;
    if (!loop.index(words))
        return false;
    Loop::Change change;
    for (auto vote : loop.votes) {
        const auto candidate = loop.match(vote[4], program);
        if (!candidate.vote_input)
            continue;
        if (change.vote_input)
            return false;
        change = candidate;
    }
    if (!change.vote_input)
        return false;
    const auto at = change.vote_input - words.data();
    const Word test = words[3], type = words[at + 1];
    if (program == wind_boundary) {
        words[at + 4] = change.keep;
    } else if (program == water_tiles) {
        words.insert(words.begin() + at, {
            (5u << 16) | OpULessThanEqual, type, test, change.next, change.limit,
            (5u << 16) | OpIEqual, type, test + 1, change.zero, change.hit,
            (5u << 16) | OpLogicalAnd, type, test + 2, test, test + 1});
        words[at + 15 + 4] = test + 2;
        words[3] = test + 3;
    } else {
        words.insert(words.begin() + at, {(5u << 16) | OpULessThan, type, test, change.next, change.limit});
        words[at + 5 + 4] = test;
        words[3] = test + 1;
    }
    return true;
}
} // namespace host::gfx::rtx_compat
