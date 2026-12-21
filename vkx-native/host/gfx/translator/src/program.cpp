#include "program.h"

#include "print.h"

namespace xlat {

using namespace isa;

const char* reason_name(Reason r) {
    static const char* n[] = {"none",
                              "unknown_word",
                              "past_end",
                              "branch_into_instruction",
                              "branch_out_of_range",
                              "unresolved_call",
                              "irreducible",
                              "unsupported_operation",
                              "unsupported_form",
                              "unsupported_construct",
                              "bad_container",
                              "unsupported_stage"};
    static_assert(sizeof n / sizeof *n == size_t(Reason::count));
    return n[size_t(r)];
}

namespace {

bool is_branch(uint16_t op) {
    return op == I_s_branch || op == I_s_cbranch_scc0 || op == I_s_cbranch_scc1 || op == I_s_cbranch_vccz ||
           op == I_s_cbranch_vccnz || op == I_s_cbranch_execz || op == I_s_cbranch_execnz;
}

bool refuse(Refusal& ref, Reason why, uint32_t off, std::string text = {}, std::string detail = {}) {
    ref.reason = why;
    ref.offset = off;
    ref.text = std::move(text);
    ref.detail = std::move(detail);
    return false;
}

// The 32-bit value of a literal or integer inline-constant operand.
uint32_t scalar_value(const Inst& in, uint16_t r) {
    if (r == kLiteral)
        return in.lit;
    if (r >= 128 && r <= 192)
        return r - 128;
    if (r >= 193 && r <= 208)
        return uint32_t(192 - int(r));
    return 0;
}

// The target byte offset of the long jump whose s_setpc_b64 is insts[k] (the three before it in the same straight
// run, from `first`), or -1.
int64_t long_jump(const PodVec<Inst>& insts, size_t k, size_t first) {
    if (k < first + 3)
        return -1;
    const Inst &pc = insts[k - 3], &lo = insts[k - 2], &hi = insts[k - 1], &set = insts[k];
    const uint16_t r = set.src[0];
    const bool add = lo.op == I_s_add_u32 && hi.op == I_s_addc_u32, sub = lo.op == I_s_sub_u32 && hi.op == I_s_subb_u32;
    if (pc.op != I_s_getpc_b64 || pc.dst != r || !(add || sub) || lo.dst != r || lo.src[0] != r ||
        lo.src[1] != kLiteral || hi.dst != r + 1 || hi.src[0] != r + 1 || scalar_value(hi, hi.src[1]) != 0 ||
        hi.src[1] == kLiteral)
        return -1;
    return (int64_t(pc.off) + 4 + (add ? int64_t(lo.lit) : -int64_t(lo.lit))) & 0xffffffff;
}

} // namespace

// The successor rule is the census's (tests/census.py, cfg), so that the reachable set and the graph
// can be compared with it program by program: a call made with s_getpc / s_add_u32 / s_swappc goes to its target;
// a long jump, the compiler's branch past the 16-bit range (s_getpc_b64 s[n:n+1]; s_add_u32 or s_sub_u32 sn, sn,
// literal; s_addc_u32 or s_subb_u32 sn+1, sn+1, 0; s_setpc_b64 s[n:n+1], in a row: 1,431 in the 13 compute programs
// that have any), goes to its target; any other s_setpc returns to every resolved call's return site (or leaves the
// program when there is none).
bool decode_program(const uint32_t* code, uint32_t words, int wave, Decoded& out, Refusal& ref) {
    out.clear();
    out.words = words;
    out.wave = wave;
    out.at.assign(words, 0);
    constexpr uint32_t kInterior = Decoded::kInterior;
    auto& at = out.at;
    auto& work = out.work; // word offsets still to decode from
    auto& return_sites = out.return_sites;
    work.clear();
    return_sites.clear();
    bool setpc_seen = false;
    bool in_order = true;
    uint32_t last_off = 0;
    out.insts.reserve(words);
    work.push_back(0);
    while (!work.empty()) {
        uint32_t k = work.back();
        work.pop_back();
        const size_t run_start = out.insts.size(); // the current straight run, for resolving calls
        for (;;) {
            if (k >= words)
                return refuse(ref, Reason::past_end, k * 4, {}, "control reaches the end of the code");
            if (at[k]) {
                if (at[k] == kInterior)
                    return refuse(ref, Reason::branch_into_instruction, k * 4, {},
                                  "control reaches a word inside another instruction");
                break; // already decoded from here on
            }
            Inst& in = out.insts.grow(); // within the reserved capacity: no allocation
            uint32_t n = decode(code + k, words - k, k * 4, in);
            if (!n)
                return refuse(ref, Reason::unknown_word, k * 4, print(in, wave), "a reachable word the table lacks");
            const uint32_t idx = uint32_t(out.insts.size());
            in_order &= idx == 1 || in.off > last_off;
            last_off = in.off;
            at[k] = idx;
            for (uint32_t j = 1; j < n; j++) {
                if (at[k + j])
                    return refuse(ref, Reason::branch_into_instruction, (k + j) * 4, print(in, wave),
                                  "two instructions overlap");
                at[k + j] = kInterior;
            }
            const uint16_t op = in.op;
            const uint32_t next = k + n;
            if (op == I_s_endpgm || op == I_s_code_end)
                break;
            if (is_branch(op)) {
                int32_t t = in.branch_target();
                if (t < 0 || uint32_t(t) >= words * 4)
                    return refuse(ref, Reason::branch_out_of_range, in.off, print(in, wave));
                work.push_back(uint32_t(t) / 4);
                if (op == I_s_branch)
                    break;
                k = next;
                continue;
            }
            if (op == I_s_swappc_b64) {
                // The census's rule: an s_getpc_b64 of the same pair within the eleven instructions before, and
                // the last s_add_u32 of its low half after it.
                const uint16_t reg = in.src[0];
                int64_t target = -1;
                const size_t cur = idx - 1;
                for (size_t j = cur; j-- > run_start && cur - j <= 11;) {
                    const Inst& p = out.insts[j];
                    if (p.op == I_s_getpc_b64 && p.dst == reg) {
                        uint32_t add = 0;
                        for (size_t q = j + 1; q < cur; q++) {
                            const Inst& a = out.insts[q];
                            if (a.op == I_s_add_u32 && a.dst == reg)
                                add = scalar_value(a, a.src[1]);
                        }
                        target = (int64_t(p.off) + 4 + add) & 0xffffffff;
                        break;
                    }
                }
                if (target >= 0) {
                    if (target >= int64_t(words) * 4 || target % 4)
                        return refuse(ref, Reason::branch_out_of_range, in.off, print(in, wave),
                                      "a call outside the program");
                    out.calls.push_back(uint64_t(in.off) << 32 | uint32_t(target));
                    work.push_back(uint32_t(target / 4));
                    return_sites.push_back(next);
                    if (setpc_seen)
                        work.push_back(next);
                    break;
                }
                k = next; // the vertex fetch (or another external call): control comes back here
                continue;
            }
            if (op == I_s_setpc_b64) {
                if (const int64_t t = long_jump(out.insts, idx - 1, run_start); t >= 0) {
                    if (t >= int64_t(words) * 4 || t % 4)
                        return refuse(ref, Reason::branch_out_of_range, in.off, print(in, wave),
                                      "a long jump outside the program");
                    out.jumps.push_back(uint64_t(in.off) << 32 | uint32_t(t));
                    work.push_back(uint32_t(t / 4));
                    break;
                }
                if (!setpc_seen) {
                    setpc_seen = true;
                    for (uint32_t r : return_sites)
                        work.push_back(r);
                }
                break;
            }
            k = next;
        }
    }
    if (in_order)
        return true;
    // Offset order.
    auto& sorted = out.scratch;
    sorted.clear();
    sorted.reserve(out.insts.size());
    for (uint32_t k = 0; k < words; k++)
        if (at[k] && at[k] != kInterior) {
            sorted.push_back(out.insts[at[k] - 1]);
            at[k] = uint32_t(sorted.size());
        }
    out.insts.swap(sorted);
    return true;
}

} // namespace xlat
