// Static image-class and descriptor-field lattice helpers for Unit E4 (spv_image.{h,cpp}).
//
// Propagates 32-bit known bits alongside a 3-bit GFX10 numeric format class mask (0=float, 1=sint, 2=uint) over
// live T# word-1 SSA values (and word-3 / word-4 fields for resinfo and cube-array folding). Every transfer function
// is monotone over a finite-height lattice so bounded fixed-point evaluation over cyclic Phis is sound.
#pragma once

#include "../emit.h" // kGfx10UintMask, kGfx10SintMask, gfx10_format_class
#include "ir.h"
#include "ir_eval.h"
#include "known_bits.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

namespace xlat::ir::image {

inline constexpr uint8_t kClassFloat = 1u << 0; // class 0: float / unorm / snorm / srgb / bc / other
inline constexpr uint8_t kClassSint = 1u << 1;  // class 1: signed integer
inline constexpr uint8_t kClassUint = 1u << 2;  // class 2: unsigned integer
inline constexpr uint8_t kClassAll = kClassFloat | kClassSint | kClassUint;

inline constexpr uint32_t kFmtShift = 20u;
inline constexpr uint32_t kFmtWidth = 9u;
inline constexpr uint32_t kFmtFieldMask = 0x1ffu;
inline constexpr uint32_t kFmtMask = kFmtFieldMask << kFmtShift; // T# word 1 bits 28:20

static_assert((kGfx10UintMask[0] & kGfx10SintMask[0]) == 0);
static_assert((kGfx10UintMask[1] & kGfx10SintMask[1]) == 0);
static_assert((kGfx10UintMask[2] & kGfx10SintMask[2]) == 0);
static_assert((kGfx10UintMask[3] & kGfx10SintMask[3]) == 0);
static_assert((kGfx10UintMask[4] & kGfx10SintMask[4]) == 0);

using KnownBits32 = ::xlat::ir::KnownBits32;

// True when `a + b` cannot carry into bit 20 and `b` is proven 0 across bits 28:20 (so `a + b` keeps `a`'s format).
inline constexpr bool add_preserves_fmt_bits(KnownBits32 a, KnownBits32 b) {
    if ((b.zero & kFmtMask) != kFmtMask)
        return false;
    const uint32_t max_a = ~a.zero, max_b = ~b.zero;
    const uint32_t max_c = (max_a + max_b) ^ max_a ^ max_b;
    return (max_c & (1u << kFmtShift)) == 0;
}

// Exact reachable 3-bit numeric class mask across all 9-bit GFX10 formats matching `kb` on bits 28:20.
inline uint8_t class_mask_from_known_bits(KnownBits32 kb) {
    if (kb.conflict())
        return 0;
    const uint32_t f_zero = (kb.zero >> kFmtShift) & kFmtFieldMask;
    const uint32_t f_one = (kb.one >> kFmtShift) & kFmtFieldMask;
    if ((f_zero & f_one) != 0)
        return 0;
    if ((f_zero | f_one) == kFmtFieldMask)
        return uint8_t(1u << gfx10_format_class(f_one));

    const uint32_t b_zero = f_zero >> 6, b_one = f_one >> 6;
    const uint32_t k_zero = f_zero & 63u, k_one = f_one & 63u;
    static constexpr uint64_t kBit1[6] = {
        0xaaaaaaaaaaaaaaaaull, 0xccccccccccccccccull, 0xf0f0f0f0f0f0f0f0ull,
        0xff00ff00ff00ff00ull, 0xffff0000ffff0000ull, 0xffffffff00000000ull,
    };
    uint64_t k_match = ~0ull;
    for (int i = 0; i < 6; i++) {
        if ((k_one >> i) & 1u)
            k_match &= kBit1[i];
        else if ((k_zero >> i) & 1u)
            k_match &= ~kBit1[i];
    }
    uint8_t out = 0;
    for (uint32_t b = 0; b < 8u && out != kClassAll; b++) {
        if ((b & b_zero) != 0 || (b & b_one) != b_one)
            continue;
        const uint64_t u_mask = b < 5u ? kGfx10UintMask[b] : 0ull;
        const uint64_t s_mask = b < 5u ? kGfx10SintMask[b] : 0ull;
        const uint64_t f_mask = ~(u_mask | s_mask);
        if (k_match & u_mask)
            out |= kClassUint;
        if (k_match & s_mask)
            out |= kClassSint;
        if (k_match & f_mask)
            out |= kClassFloat;
    }
    return out;
}

// Exact reachable 3-bit numeric class mask over GFX10 format values in [lo, hi] (inclusive).
inline uint8_t class_mask_from_range(uint32_t lo, uint32_t hi) {
    if (lo > hi || lo > kFmtFieldMask)
        return 0;
    hi = std::min(hi, kFmtFieldMask);
    uint8_t out = 0;
    for (uint32_t b = lo >> 6; b <= (hi >> 6) && out != kClassAll; b++) {
        const uint32_t k0 = (b == (lo >> 6)) ? (lo & 63u) : 0u;
        const uint32_t k1 = (b == (hi >> 6)) ? (hi & 63u) : 63u;
        const uint64_t len = uint64_t(k1 - k0 + 1u);
        const uint64_t span = (len == 64u ? ~0ull : ((1ull << len) - 1ull)) << k0;
        const uint64_t u_mask = b < 5u ? kGfx10UintMask[b] : 0ull;
        const uint64_t s_mask = b < 5u ? kGfx10SintMask[b] : 0ull;
        const uint64_t f_mask = ~(u_mask | s_mask);
        if (span & u_mask)
            out |= kClassUint;
        if (span & s_mask)
            out |= kClassSint;
        if (span & f_mask)
            out |= kClassFloat;
    }
    return out;
}

// Combined T# word-1 abstract value: known bits + exact reachable class set + per-class known bits + canonical
// format-preserving SSA origin.
struct Word1Fact {
    KnownBits32 bits = KnownBits32::unknown();
    KnownBits32 cls_bits[3] = {KnownBits32::unknown(), KnownBits32::unknown(), KnownBits32::unknown()};
    uint8_t cls_mask = kClassAll;
    bool empty = false;
    ValueId fmt_source = 0;

    static constexpr Word1Fact bottom() {
        return {KnownBits32::unknown(),
                {KnownBits32::unknown(), KnownBits32::unknown(), KnownBits32::unknown()},
                0,
                true,
                0};
    }
    static constexpr Word1Fact top(ValueId src = 0) {
        return {KnownBits32::unknown(),
                {KnownBits32::unknown(), KnownBits32::unknown(), KnownBits32::unknown()},
                kClassAll,
                false,
                src};
    }
    static Word1Fact from_const(uint32_t v) {
        const uint8_t sc = gfx10_format_class((v >> kFmtShift) & kFmtFieldMask);
        Word1Fact f;
        f.bits = KnownBits32::constant(v);
        f.cls_mask = uint8_t(1u << sc);
        f.cls_bits[sc] = f.bits;
        return f;
    }
    static Word1Fact from_bits(KnownBits32 b, ValueId src = 0) {
        if (b.conflict())
            return bottom();
        const uint8_t cm = class_mask_from_known_bits(b);
        if (!cm)
            return bottom();
        return {b, {b, b, b}, cm, false, src};
    }

    constexpr bool operator==(const Word1Fact& o) const {
        if (empty != o.empty || bits != o.bits || cls_mask != o.cls_mask || fmt_source != o.fmt_source)
            return false;
        for (int k = 0; k < 3; k++)
            if (((cls_mask >> k) & 1u) && cls_bits[k] != o.cls_bits[k])
                return false;
        return true;
    }
    constexpr bool operator!=(const Word1Fact& o) const { return !(*this == o); }

    static Word1Fact join(const Word1Fact& a, const Word1Fact& b) {
        if (a.empty)
            return b;
        if (b.empty)
            return a;
        Word1Fact out;
        out.bits = KnownBits32::join(a.bits, b.bits);
        out.cls_mask = uint8_t((a.cls_mask | b.cls_mask) & class_mask_from_known_bits(out.bits));
        out.empty = out.cls_mask == 0;
        out.fmt_source = (a.fmt_source && a.fmt_source == b.fmt_source) ? a.fmt_source : 0;
        for (int k = 0; k < 3; k++) {
            const bool ha = ((a.cls_mask >> k) & 1u) != 0;
            const bool hb = ((b.cls_mask >> k) & 1u) != 0;
            if (ha && hb)
                out.cls_bits[k] = KnownBits32::join(a.cls_bits[k], b.cls_bits[k]);
            else if (ha)
                out.cls_bits[k] = a.cls_bits[k];
            else if (hb)
                out.cls_bits[k] = b.cls_bits[k];
        }
        return out;
    }

    void refine_bits(KnownBits32 extra) {
        if (empty)
            return;
        bits.zero |= extra.zero;
        bits.one |= extra.one;
        if (bits.conflict()) {
            *this = bottom();
            return;
        }
        cls_mask &= class_mask_from_known_bits(bits);
        for (int k = 0; k < 3; k++) {
            if (!((cls_mask >> k) & 1u))
                continue;
            cls_bits[k].zero |= extra.zero;
            cls_bits[k].one |= extra.one;
            if (cls_bits[k].conflict() || !(class_mask_from_known_bits(cls_bits[k]) & (1u << k)))
                cls_mask &= uint8_t(~(1u << k));
        }
        if (!cls_mask)
            *this = bottom();
    }

    void refine_class_mask(uint8_t mask) {
        if (empty)
            return;
        cls_mask &= mask;
        if (!cls_mask)
            *this = bottom();
    }

    // For a 2-class fact containing `target_cls`, finds a single bit position that separates `target_cls` from the
    // other reachable class (so runtime classification lowers to a single `(word1 & bit_mask) !=/== 0` test).
    bool separating_bit(uint32_t target_cls, uint32_t& bit_mask_out, bool& want_one_out) const {
        if (empty || std::popcount(cls_mask) != 2 || target_cls >= 3 || !((cls_mask >> target_cls) & 1u))
            return false;
        const uint32_t other_cls = uint32_t(std::countr_zero(uint8_t(cls_mask & ~(1u << target_cls))));
        const uint32_t t1_o0 = cls_bits[target_cls].one & cls_bits[other_cls].zero;
        const uint32_t t0_o1 = cls_bits[target_cls].zero & cls_bits[other_cls].one;
        if (const uint32_t m = (t1_o0 & kFmtMask) ? (t1_o0 & kFmtMask) : t1_o0) {
            bit_mask_out = 1u << std::countr_zero(m);
            want_one_out = true;
            return true;
        }
        if (const uint32_t m = (t0_o1 & kFmtMask) ? (t0_o1 & kFmtMask) : t0_o1) {
            bit_mask_out = 1u << std::countr_zero(m);
            want_one_out = false;
            return true;
        }
        return false;
    }
};

// Cube-array predicate state over T# word 4 (`(w4 & 0x1fff) > ((w4 >> 16) & 0x1fff) + 5`):
// returns 0 (always non-arrayed cube), 1 (always arrayed cube), or -1 (dynamic).
inline int cube_array_from_known_bits(KnownBits32 w4_kb) {
    if (w4_kb.conflict())
        return -1;
    const uint32_t last_min = w4_kb.one & 0x1fffu;
    const uint32_t last_max = (~w4_kb.zero) & 0x1fffu;
    const uint32_t base_min = (w4_kb.one >> 16) & 0x1fffu;
    const uint32_t base_max = ((~w4_kb.zero) >> 16) & 0x1fffu;
    if (last_max <= base_min + 5u)
        return 0;
    if (last_min > base_max + 5u)
        return 1;
    return -1;
}

// Resinfo null-format predicate over T# word 1 bits 28:20 (formats 0, 78..127, 155, 294..511):
// returns 0 (never null), 1 (always null), or -1 (dynamic).
inline int resinfo_null_fmt_state(KnownBits32 w1_kb) {
    if (w1_kb.conflict())
        return -1;
    const uint32_t f_zero = (w1_kb.zero >> kFmtShift) & kFmtFieldMask;
    const uint32_t f_one = (w1_kb.one >> kFmtShift) & kFmtFieldMask;
    if ((f_zero | f_one) == 0)
        return -1;
    auto is_null_fmt = [](uint32_t fmt) {
        return fmt == 0u || fmt == 155u || (fmt >= 78u && fmt <= 127u) || fmt >= 294u;
    };
    if ((f_zero | f_one) == kFmtFieldMask)
        return is_null_fmt(f_one) ? 1 : 0;
    bool seen_null = false, seen_non_null = false;
    for (uint32_t f = 0; f <= kFmtFieldMask; f++) {
        if ((f & f_zero) != 0 || (f & f_one) != f_one)
            continue;
        if (is_null_fmt(f))
            seen_null = true;
        else
            seen_non_null = true;
        if (seen_null && seen_non_null)
            return -1;
    }
    if (seen_null && !seen_non_null)
        return 1;
    if (!seen_null && seen_non_null)
        return 0;
    return -1;
}

// 16-bit mask of reachable T# TYPE values (word 3 bits 31:28, 0..15).
inline uint16_t resinfo_typ_mask(KnownBits32 w3_kb) {
    if (w3_kb.conflict())
        return 0xffffu;
    const uint32_t t_zero = (w3_kb.zero >> 28) & 0xfu;
    const uint32_t t_one = (w3_kb.one >> 28) & 0xfu;
    uint16_t out = 0;
    for (uint32_t t = 0; t < 16u; t++) {
        if ((t & t_zero) == 0 && (t & t_one) == t_one)
            out |= uint16_t(1u << t);
    }
    return out ? out : uint16_t(0xffffu);
}

// Static truth state of a predicate whose true-set is `want_bits` against reachable bitmask `reach_bits`.
// Returns 1 (always true), 0 (always false), or -1 (dynamic).
inline int mask_pred_state(uint16_t reach_bits, uint16_t want_bits) {
    if ((reach_bits & want_bits) == 0)
        return 0;
    if ((reach_bits & ~want_bits) == 0)
        return 1;
    return -1;
}

// Compact POD per-root-slot T# numeric format class fact for direct-root UBO descriptors (root_table 0..2).
// Exposed publicly in <xlat/translator.h> and aliased here for internal IR & test consumers.
using ::xlat::ImageClassSlotRecipe;
using ::xlat::ImageMetaSlotRecipe;
using ::xlat::RootImageClassFact;
using ::xlat::RootImageMetaFact;
static_assert(std::is_trivially_copyable_v<RootImageClassFact>);
static_assert(std::is_standard_layout_v<RootImageClassFact>);
static_assert(std::is_trivially_copyable_v<RootImageMetaFact>);
static_assert(std::is_standard_layout_v<RootImageMetaFact>);
static_assert(kClassFloat == ::xlat::kImageClassFloat && kClassSint == ::xlat::kImageClassSint &&
              kClassUint == ::xlat::kImageClassUint && kClassAll == ::xlat::kImageClassAll);

// Access-kind flags for discovered direct-root T# slots.
inline constexpr uint8_t kDirectSlotSampled = ::xlat::kDirectImageSlotSampled;
inline constexpr uint8_t kDirectSlotStorage = ::xlat::kDirectImageSlotStorage;

// One unique direct-root (root_table < 3, constant byte_offset) T# word-1 coordinate read by class-sensitive image
// operations in an IrModule, so the host knows exactly which root slots to snapshot and verify at bind/execution time.
struct DirectRootImageSlot {
    uint8_t root_table = 0;   // direct root descriptor table index (0, 1, or 2)
    uint8_t flags = 0;        // kDirectSlotSampled / kDirectSlotStorage
    uint16_t byte_offset = 0; // byte offset of T# word 1 within root table
    uint16_t use_count = 0;   // count of class-sensitive image ops directly reading this slot
    uint16_t root_dword = 0;  // packed root-argument dword index of the table handle
    bool unique_origin = true;
    constexpr bool operator==(const DirectRootImageSlot& o) const = default;
};

// Looks up `(root_table, byte_offset, root_dword)` in `facts` (sorted or unsorted). Intersects matching valid masks;
// returns `kClassAll` if absent, out of range, mismatched root_dword, or contradictory so unproved/malformed facts
// safely retain dynamic dispatch.
inline uint8_t lookup_root_image_class_mask(std::span<const RootImageClassFact> facts, uint8_t root_table,
                                            uint32_t byte_offset,
                                            uint16_t root_dword = RootImageClassFact::kAnyRootDword) {
    if (facts.empty() || root_table >= 3u || byte_offset > 0xffffu)
        return kClassAll;
    const uint16_t off16 = uint16_t(byte_offset);
    uint8_t mask = kClassAll;
    bool matched = false;
    for (const RootImageClassFact& f : facts) {
        if (f.root_table != root_table || f.byte_offset != off16)
            continue;
        if (f.root_dword != RootImageClassFact::kAnyRootDword && root_dword != RootImageClassFact::kAnyRootDword &&
            f.root_dword != root_dword)
            continue;
        const uint8_t valid = uint8_t(f.class_mask & kClassAll);
        if (!valid)
            continue;
        mask = matched ? uint8_t(mask & valid) : valid;
        matched = true;
    }
    return (matched && mask != 0u) ? mask : kClassAll;
}

// Canonicalizes a span of RootImageClassFacts: drops invalid/noop/contradictory entries, merges duplicates by
// intersecting class masks, and sorts canonically by (root_table, byte_offset, root_dword).
inline std::vector<RootImageClassFact> canonicalize_root_image_classes(std::span<const RootImageClassFact> facts) {
    std::vector<RootImageClassFact> out;
    if (facts.empty())
        return out;
    std::vector<RootImageClassFact> tmp;
    tmp.reserve(facts.size());
    for (const RootImageClassFact& f : facts) {
        const uint8_t valid = uint8_t(f.class_mask & kClassAll);
        if (f.root_table >= 3u || valid == 0u)
            continue;
        tmp.push_back({f.root_table, f.byte_offset, valid, f.root_dword});
    }
    std::sort(tmp.begin(), tmp.end(), [](const RootImageClassFact& a, const RootImageClassFact& b) {
        if (a.root_table != b.root_table)
            return a.root_table < b.root_table;
        if (a.byte_offset != b.byte_offset)
            return a.byte_offset < b.byte_offset;
        return a.root_dword < b.root_dword;
    });
    out.reserve(tmp.size());
    for (size_t i = 0; i < tmp.size();) {
        const uint8_t tbl = tmp[i].root_table;
        const uint16_t off = tmp[i].byte_offset;
        const uint16_t dw = tmp[i].root_dword;
        uint8_t mask = tmp[i].class_mask;
        size_t j = i + 1;
        while (j < tmp.size() && tmp[j].root_table == tbl && tmp[j].byte_offset == off && tmp[j].root_dword == dw) {
            mask = uint8_t(mask & tmp[j].class_mask);
            ++j;
        }
        if (mask != 0u && mask != kClassAll)
            out.push_back({tbl, off, mask, dw});
        i = j;
    }
    return out;
}

// Discovers all direct-root (root_table < 3, constant byte_offset) T# word-1 slots read by class-sensitive image ops
// across live and outlined blocks, deduplicated and canonically sorted by (root_table, byte_offset).
std::vector<DirectRootImageSlot> discover_direct_root_image_slots(const IrModule& ir);

// Builds the canonical Stage 6C slot dependency recipe for `ir` given `active_facts`, verifying a unique root-dword
// origin for every slot (ambiguous or dynamic origins are flagged `unique_origin = false` and kept generic).
std::vector<ImageClassSlotRecipe> build_image_class_slot_recipes(const IrModule& ir,
                                                                 std::span<const RootImageClassFact> active_facts = {});

// What the analyses of a descriptor's words read besides the module's instructions: a pass before emission fills
// it from its options, the image writer from its context.
struct WordScope {
    const IrModule& ir;
    const Cfg& main;          // the body's graph (an outlined function's is in the module: OutlinedFn::cfg)
    bool independent = false; // WaveMode::Independent
    bool quad_model = false;  // the pixel stage's quad model
    bool lockstep = false;    // WaveMode::WorkgroupLockstep
    std::span<const RootImageClassFact> root_classes = {};
};

// How `the class of word 1 is target` is computed, by what is known of the word: one bit of it where one bit tells
// its two classes apart, else the test of one class (or its negation where the third class is excluded), else the
// full class compared.
struct ClassIsForm {
    enum Kind : uint8_t { Bit, Sint, Uint, NotSint, NotUint, FullClass };
    Kind kind = FullClass;
    uint32_t target = 0;
    uint32_t mask = 0; // Bit: the bit, and whether the target class has it set
    bool want_one = false;
    // As a LowImgClassIs carries it (ir.h).
    uint64_t imm() const {
        return uint64_t(target) | uint64_t(kind) << 2 | uint64_t(want_one) << 5 | uint64_t(mask) << 32;
    }
    static ClassIsForm of_imm(uint64_t imm) {
        return {Kind((imm >> 2) & 7u), uint32_t(imm & 3u), uint32_t(imm >> 32), ((imm >> 5) & 1u) != 0};
    }
};
inline ClassIsForm class_is_form(const Word1Fact& fact, uint32_t target) {
    const uint8_t cm = (fact.empty || !fact.cls_mask) ? kClassAll : fact.cls_mask;
    ClassIsForm f;
    f.target = target;
    if (!fact.empty && fact.separating_bit(target, f.mask, f.want_one))
        f.kind = ClassIsForm::Bit;
    else if (target == 1u)
        f.kind = ClassIsForm::Sint;
    else if (target == 2u)
        f.kind = (cm & kClassFloat) ? ClassIsForm::Uint : ClassIsForm::NotSint;
    else if ((cm & kClassSint) == 0)
        f.kind = ClassIsForm::NotUint;
    else if ((cm & kClassUint) == 0)
        f.kind = ClassIsForm::NotSint;
    return f;
}

// Canonical immutable descriptor word-1 identity:
//  - Direct-root read-only UBO/RootArg slots match by canonical RootWord key (immutable across the invocation).
//  - Any other word-1 (e.g. bindless SLoad, Phi, Select, or register-constructed descriptor) matches ONLY by its
//    exact SSA ValueId after stripping format-preserving copies/bitcasts/ReadFirstLane — never equating two distinct
//    SLoads from potentially mutable memory so descriptor rewrites can never observe a stale cached class.
std::string canonical_word1_key(const IrModule& ir, ValueId word1_ir, const Word1Fact& fact);
// Whether two image accesses name the same descriptor, word by word (a load through a descriptor the program stores
// through reads a storage image).
bool same_descriptor(const IrModule& ir, const IrInst& a, const IrInst& b);
// Whether an image access runs in every lane: it has no exec, or one that is always on.
bool runs_in_every_lane(const IrModule& ir, const IrInst& access);
// Whether a wave-uniform read's exec branch is elided: some lane is active wherever it is reached, so its
// descriptor is valid in every lane (and the lifter's LaneSelect discards the inactive lanes' results).
bool uniform_read_elides_exec(const WordScope& sc, const IrInst& ins);

// What is known of word 1 of the image descriptor `target` reads, where it reads it: its bits, the numeric classes
// its format can have, and the word behind it whose format it still has (Word1Fact::fmt_source).
Word1Fact word1_fact(const WordScope& sc, const IrInst& target, ValueId word1_ir);
ValueId strip_word_wrappers(const IrModule& ir, ValueId v);
int infer_cube_array(const WordScope& sc, const IrInst& ins, ValueId word4_ir,
                     std::span<const RootImageMetaFact> meta_facts);
int infer_resinfo_null_fmt(const WordScope& sc, const IrInst& ins, ValueId word1_ir);
uint16_t infer_resinfo_typ_mask(const WordScope& sc, const IrInst& ins, ValueId word3_ir,
                                std::span<const RootImageMetaFact> meta_facts);
bool resolve_sampler_plan(const WordScope& sc, const IrInst& ins, const ValueId* samp,
                          IrModule::LowSamplerPlan& out_plan, std::string& err);
bool resolve_sample_const_offset(const IrModule& ir, const IrInst& ins, int32_t const_off[3], std::string& err);
bool already_quad_any_guarded(const WordScope& sc, BlockId blk, ValueId eb);

// Thread-local hook supplying per-root-slot T# class facts to `spv_image` / `Word1Eval` (for tests and prior to
// coordinator `xlat::Input` plumbing; per-SpvEmitCtx override is also exposed in `spv_image.h`).
void set_root_image_classes_for_test(std::span<const RootImageClassFact> facts);
std::span<const RootImageClassFact> active_root_image_classes_for_test();

class ScopedRootImageClassFacts {
  public:
    explicit ScopedRootImageClassFacts(std::span<const RootImageClassFact> facts);
    ~ScopedRootImageClassFacts();
    ScopedRootImageClassFacts(const ScopedRootImageClassFacts&) = delete;
    ScopedRootImageClassFacts& operator=(const ScopedRootImageClassFacts&) = delete;

  private:
    std::vector<RootImageClassFact> prev_;
};

// Sanitizes a single RootImageMetaFact (validates ranges, zeroes unset fields). Returns false if completely invalid.
inline bool sanitize_root_image_meta_fact(const RootImageMetaFact& in, RootImageMetaFact& out) {
    out = {};
    if (in.root_table >= 3u || (in.byte_offset & 3u) != 0u || uint32_t(in.byte_offset) + 32u > 0x10000u)
        return false;
    uint8_t fm = uint8_t(in.field_mask & ::xlat::kImgMetaAll);
    if ((fm & ::xlat::kImgMetaDescType) && in.desc_type >= 16u)
        fm &= uint8_t(~::xlat::kImgMetaDescType);
    if (!fm)
        return false;
    out.root_table = in.root_table;
    out.field_mask = fm;
    out.byte_offset = in.byte_offset;
    out.root_dword = in.root_dword;
    out.is_cube_array = (fm & ::xlat::kImgMetaCubeArray) ? in.is_cube_array : false;
    out.desc_type = (fm & ::xlat::kImgMetaDescType) ? in.desc_type : 0u;
    return true;
}

// Looks up `(root_table, byte_offset, root_dword)` in `facts` (sorted or unsorted). Merges matching entries;
// contradictory claims on a field clear that field bit so unproved/conflicting facts safely stay dynamic.
inline RootImageMetaFact lookup_root_image_meta(std::span<const RootImageMetaFact> facts, uint8_t root_table,
                                                uint32_t byte_offset,
                                                uint16_t root_dword = RootImageMetaFact::kAnyRootDword) {
    RootImageMetaFact out{};
    if (facts.empty() || root_table >= 3u || (byte_offset & 3u) != 0u || byte_offset + 32u > 0x10000u)
        return out;
    const uint16_t off16 = uint16_t(byte_offset);
    uint8_t conflict_mask = 0;
    for (const RootImageMetaFact& raw : facts) {
        RootImageMetaFact f;
        if (!sanitize_root_image_meta_fact(raw, f))
            continue;
        if (f.root_table != root_table || f.byte_offset != off16)
            continue;
        if (f.root_dword != RootImageMetaFact::kAnyRootDword && root_dword != RootImageMetaFact::kAnyRootDword &&
            f.root_dword != root_dword)
            continue;
        if ((f.field_mask & ::xlat::kImgMetaCubeArray) && !(conflict_mask & ::xlat::kImgMetaCubeArray)) {
            if (!(out.field_mask & ::xlat::kImgMetaCubeArray)) {
                out.field_mask |= ::xlat::kImgMetaCubeArray;
                out.is_cube_array = f.is_cube_array;
            } else if (out.is_cube_array != f.is_cube_array) {
                conflict_mask |= ::xlat::kImgMetaCubeArray;
                out.field_mask &= uint8_t(~::xlat::kImgMetaCubeArray);
                out.is_cube_array = false;
            }
        }
        if ((f.field_mask & ::xlat::kImgMetaDescType) && !(conflict_mask & ::xlat::kImgMetaDescType)) {
            if (!(out.field_mask & ::xlat::kImgMetaDescType)) {
                out.field_mask |= ::xlat::kImgMetaDescType;
                out.desc_type = f.desc_type;
            } else if (out.desc_type != f.desc_type) {
                conflict_mask |= ::xlat::kImgMetaDescType;
                out.field_mask &= uint8_t(~::xlat::kImgMetaDescType);
                out.desc_type = 0u;
            }
        }
    }
    if (out.field_mask) {
        out.root_table = root_table;
        out.byte_offset = off16;
        out.root_dword = root_dword;
    }
    return out;
}

// Canonicalizes a span of RootImageMetaFacts: validates, zeroes unset fields, resolves contradictions by dropping the
// conflicting field bit, deduplicates identical keys, and sorts canonically by (root_table, byte_offset, root_dword).
inline std::vector<RootImageMetaFact> canonicalize_root_image_meta(std::span<const RootImageMetaFact> facts) {
    std::vector<RootImageMetaFact> out;
    if (facts.empty())
        return out;
    std::vector<RootImageMetaFact> tmp;
    tmp.reserve(facts.size());
    for (const RootImageMetaFact& raw : facts) {
        RootImageMetaFact f;
        if (sanitize_root_image_meta_fact(raw, f))
            tmp.push_back(f);
    }
    std::sort(tmp.begin(), tmp.end(), [](const RootImageMetaFact& a, const RootImageMetaFact& b) {
        if (a.root_table != b.root_table)
            return a.root_table < b.root_table;
        if (a.byte_offset != b.byte_offset)
            return a.byte_offset < b.byte_offset;
        return a.root_dword < b.root_dword;
    });
    out.reserve(tmp.size());
    for (size_t i = 0; i < tmp.size();) {
        const uint8_t tbl = tmp[i].root_table;
        const uint16_t off = tmp[i].byte_offset;
        const uint16_t dw = tmp[i].root_dword;
        size_t j = i + 1;
        while (j < tmp.size() && tmp[j].root_table == tbl && tmp[j].byte_offset == off && tmp[j].root_dword == dw)
            ++j;
        const RootImageMetaFact merged =
            lookup_root_image_meta(std::span<const RootImageMetaFact>(tmp.data() + i, j - i), tbl, off, dw);
        if (merged.field_mask)
            out.push_back(merged);
        i = j;
    }
    return out;
}

// Builds the canonical Stage 2A-1 direct-root T# cube-array / descriptor-type dependency recipe for `ir`.
std::vector<ImageMetaSlotRecipe> build_image_meta_slot_recipes(const IrModule& ir,
                                                               std::span<const RootImageMetaFact> active_facts = {});

} // namespace xlat::ir::image

namespace xlat {
struct Cfg;
struct Structure;
} // namespace xlat

namespace xlat::ir {
struct EmitOptions;
struct SpvEmitCtx;

namespace image {
void set_root_image_meta(SpvEmitCtx& ctx, std::span<const RootImageMetaFact> facts);
bool has_active_root_image_meta(const SpvEmitCtx& ctx);
std::span<const RootImageMetaFact> active_root_image_meta(const SpvEmitCtx& ctx,
                                                          std::vector<RootImageMetaFact>& scratch);
void publish_image_meta_slot_recipes(SpvEmitCtx& ctx);
} // namespace image

namespace mem {
std::vector<RootBufferMetaFact> canonicalize_root_buffer_meta(std::span<const RootBufferMetaFact> facts);
RootBufferMetaFact lookup_root_buffer_meta(std::span<const RootBufferMetaFact> facts, uint8_t root_table,
                                           uint32_t byte_offset, uint16_t root_dword);
void set_root_buffer_meta(SpvEmitCtx& ctx, std::span<const RootBufferMetaFact> facts);
bool has_active_root_buffer_meta(const SpvEmitCtx& ctx);
std::span<const RootBufferMetaFact> active_root_buffer_meta(const SpvEmitCtx& ctx,
                                                            std::vector<RootBufferMetaFact>& scratch);
std::vector<BufferMetaSlotRecipe> build_buffer_meta_slot_recipes(const IrModule& ir, bool direct_addresses,
                                                                 std::span<const RootBufferMetaFact> active_facts,
                                                                 bool interior_pairs);
void publish_buffer_meta_slot_recipes(SpvEmitCtx& ctx);
} // namespace mem

// Production IR -> SPIR-V entry point taking full direct-root descriptor metadata facts by lifetime-safe spans.
bool emit_ir_to_spirv_with_descriptor_meta(const IrModule& ir, const Cfg& g, const Structure& s,
                                           const EmitOptions& opts,
                                           std::span<const RootImageClassFact> root_image_classes,
                                           std::span<const RootBufferMetaFact> root_buffer_meta,
                                           std::span<const RootImageMetaFact> root_image_meta, Output& out);
// Dual-variant emission: prepares wave mode and independent-exec simplification once, emits generic_out, and emits
// direct_out only when direct-buffer planning promotes at least one CBV UBO or BUF SSBO slot.
bool emit_ir_dual_to_spirv_with_descriptor_meta(const IrModule& ir, const Cfg& g, const Structure& s,
                                                const EmitOptions& generic_opts, bool direct_auto_cbv_ubo,
                                                bool direct_auto_buf_ssbo,
                                                std::span<const RootImageClassFact> root_image_classes,
                                                std::span<const RootBufferMetaFact> root_buffer_meta,
                                                std::span<const RootImageMetaFact> root_image_meta, Output& generic_out,
                                                Output& direct_out, bool& direct_same_as_generic);
} // namespace xlat::ir
