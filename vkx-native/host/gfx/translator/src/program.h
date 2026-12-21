// A program's reachable instructions, found by following control flow from offset 0 (never by sweeping: data sits
// among the code of 1,473 programs), and the refusal that stops a translation.
#pragma once

#include "decode.h"

#include <xlat/translator.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace xlat {

// A growable array of trivially constructible records that never zeroes or constructs elements (std::vector's
// resize does both, which was a tenth of the decode time).
template <class T> struct PodVec {
    std::unique_ptr<T[]> p;
    size_t n = 0, cap = 0;
    T* begin() { return p.get(); }
    T* end() { return p.get() + n; }
    const T* begin() const { return p.get(); }
    const T* end() const { return p.get() + n; }
    size_t size() const { return n; }
    bool empty() const { return n == 0; }
    T& operator[](size_t k) { return p[k]; }
    const T& operator[](size_t k) const { return p[k]; }
    T& back() { return p[n - 1]; }
    const T& back() const { return p[n - 1]; }
    void clear() { n = 0; }
    void reserve(size_t c) {
        if (c <= cap)
            return;
        auto q = std::make_unique_for_overwrite<T[]>(c);
        if (n)
            memcpy(static_cast<void*>(q.get()), p.get(), n * sizeof(T));
        p.swap(q);
        cap = c;
    }
    T& grow() { // a new last element, uninitialised
        if (n == cap)
            reserve(cap ? cap * 2 : 64);
        return p[n++];
    }
    void push_back(const T& v) { grow() = v; }
    void swap(PodVec& o) {
        p.swap(o.p);
        std::swap(n, o.n);
        std::swap(cap, o.cap);
    }
};

struct Decoded {
    PodVec<Inst> insts;          // reachable instructions in offset order
    std::vector<uint32_t> at;    // per code word: index + 1 of the instruction starting there, kInterior inside
                                 // one, else 0
    std::vector<uint64_t> calls; // resolved calls: s_swappc byte offset << 32 | target byte offset
    std::vector<uint64_t> jumps; // long jumps (s_getpc, s_add/s_sub of a literal, s_setpc): s_setpc << 32 | target
    // Whether the s_setpc_b64 at byte offset `off` ends a long jump (its s_getpc_b64 is 16 bytes before).
    bool long_jump_at(uint32_t off) const {
        for (uint64_t j : jumps)
            if (uint32_t(j >> 32) == off)
                return true;
        return false;
    }
    uint32_t words = 0;
    int wave = 64;
    static constexpr uint32_t kInterior = 0x80000000u;
    // Working storage kept between calls, so that a thread's repeated decodes allocate nothing.
    PodVec<Inst> scratch;
    std::vector<uint32_t> work, return_sites;
    void clear() {
        insts.clear();
        at.clear();
        calls.clear();
        jumps.clear();
    }
};

// Decodes every instruction reachable from offset 0. Returns false with `ref` set on a refusal.
bool decode_program(const uint32_t* code, uint32_t words, int wave, Decoded& out, Refusal& ref);

// Is this instruction a block end, and where can control go? Fills up to two successors (byte offsets; -1 none).
// `call` is set for a resolved call's target, whose return continues at the fall-through.
inline bool is_terminator(const Inst& in) {
    using namespace isa;
    switch (in.op) {
    case I_s_endpgm:
    case I_s_branch:
    case I_s_setpc_b64:
    case I_s_cbranch_scc0:
    case I_s_cbranch_scc1:
    case I_s_cbranch_vccz:
    case I_s_cbranch_vccnz:
    case I_s_cbranch_execz:
    case I_s_cbranch_execnz:
        return true;
    default:
        return false;
    }
}

} // namespace xlat
