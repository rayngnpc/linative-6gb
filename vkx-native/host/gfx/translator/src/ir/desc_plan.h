// The descriptor plan: what is decided once for a descriptor of the root data, asked of the IR alone (stage 2 of
// the buffer family's move, lower_buf.cpp). The memory writer made these decisions while it wrote SPIR-V, in
// planners that also emitted (spv_mem_native.cpp, spv_mem_scalar.cpp); each decision that moves here is made by one
// function, which the writer's planner and the lowering both call, so the two cannot decide differently.
//
// Here so far: which descriptors a native buffer binding serves (the three slot planners), the entry guards of
// scalar-buffer loads, the root words decoded once at the head of the body (format records, image classes), and
// which descriptor decodes are precomputed. make_desc_plan() makes them in the order they depend on one another.
#pragma once

#include "mem_base.h"

#include <xlat/native_buffer_abi.h>

#include <functional>
#include <span>
#include <string>
#include <vector>

namespace xlat::ir::mem {

struct DescPlanInput {
    const IrModule& ir;
    const std::vector<uint32_t>& loop_depth; // Cfg::loop_depths
    bool direct_addresses = false;
    bool aligned_wide_loads = false;           // Input::aligned_wide_loads
    std::span<const RootBufferMetaFact> facts; // the host's, canonical (empty: none)
    // Whether a root word can be read where the body begins.
    std::function<bool(const RootWord&)> readable;
    // The slot planners' switches and facts (EmitOptions' of the same names), the device's native buffer
    // abilities, and whether the shell gives the witness table's address (every native shell does where the
    // device has a zero span).
    bool auto_cbv_ubo = false, auto_buf_ssbo = false, has_buffer_profile = false;
    std::span<const CbvUboFact> cbv_ubo_slots;
    std::span<const BufSsboFact> buf_ssbo_slots;
    native_buf::NativeBufferCaps caps;
    bool native_witness = false;
};

// --- Native buffer bindings --------------------------------------------------------------------------------------

// A descriptor read from one 16-byte slot of a root table (words 0..2 at the slot's +0, +4, +8 through one root
// argument, the slot's root dword unique): its table, byte offset, root dword, and its root key.
bool extract_direct_sbuf_slot(const IrModule& ir, ValueId w0_ir, ValueId w1_ir, ValueId w2_ir, uint8_t& table,
                              uint16_t& byte_off, uint16_t& root_dw, std::string& s3key);
// The same with word 3 at +12.
bool extract_direct_buf4_slot(const IrModule& ir, ValueId w0_ir, ValueId w1_ir, ValueId w2_ir, ValueId w3_ir,
                              uint8_t& table, uint16_t& byte_off, uint16_t& root_dw, std::string& s3key);
// True when (lo, hi) is a D3D12 Root SRV (view_lo + view_hi with !uav in RootSig::views).
bool is_root_srv(const IrModule& ir, ValueId lo, ValueId hi);
// A descriptor whose four words are read from one 32-byte-aligned slot through a root argument, each readable.
struct DirectVsharpSlot {
    uint8_t table_slot = 0;
    uint32_t byte_offset = 0;
    RootWord rw[4];
    std::string key; // canonical direct-root key across all 4 words
};
bool extract_direct_vsharp_slot(const IrModule& ir, const std::function<bool(const RootWord&)>& readable,
                                const ValueId w_ir[4], DirectVsharpSlot& out);

// A constant-buffer descriptor read as a uniform block binding, and a buffer descriptor read (or written) as a
// storage block binding: the binding, what the writer needs to spell accesses through it, and the slot as the
// Description reports it.
struct CbvUboPlan {
    std::string s3key;
    uint32_t binding = 0, declared_bytes = 0;
    CbvUboSlot slot;
};
struct BufSsboPlan {
    std::string s3key;
    uint32_t binding = 0;
    bool writable = false, stride_align4 = false, non_writable = false;
    BufSsboSlot slot;
};
// A descriptor resolved through the host's witness table at the head of the body to a native storage block or
// texel buffer (`texel`), read-write where a store goes through it.
struct NativeSlotPlan {
    DirectVsharpSlot slot;
    bool texel = false;
    bool need_rw = false;
    bool has_read = false;
    bool has_write = false;
    uint32_t count = 0;
    bool in_loop = false;
};
std::vector<CbvUboPlan> plan_cbv_ubo_slots(const DescPlanInput& in);
std::vector<BufSsboPlan> plan_buf_ssbo_slots(const DescPlanInput& in, const std::vector<CbvUboPlan>& cbv);
std::vector<NativeSlotPlan> plan_native_buffer_slots(const DescPlanInput& in, const std::vector<CbvUboPlan>& cbv,
                                                     const std::vector<BufSsboPlan>& ssbo);

// --- Entry guards ------------------------------------------------------------------------------------------------

// An entry guard: one test where the body begins that a descriptor's extent holds every guarded load through it and
// its base is aligned for their wide forms. Loads through a guarded descriptor read in place where it holds and
// call the slow function where it does not.
struct SbufGuard {
    std::string key; // the descriptor: its words 0, 1 and 2 as root_word_key, joined by '|'
    RootWord rw0, rw1, rw2;
    uint64_t max_end = 0; // the furthest byte a guarded load reads to
    uint32_t align = 4;   // the base alignment the wide forms need: 4, 8 or 16
    uint32_t loads = 0;
    bool in_loop = false;
    bool fact_stride = false; // the host gave the stride (then word 1 is not read for it)
    uint32_t eff_stride = 1;  // that stride, 0 counted as 1
};

// The root key of a scalar-buffer load's descriptor ("" when a word of it is no root word).
std::string sbuf_root_key(const IrModule& ir, const IrInst& ins);
// Whether a scalar-buffer load is one a guard is made for and may be read under: two dwords or more, not
// coherent, not looked up, at a constant offset, not already proven in extent by a host fact. `off` gets the
// offset (a multiple of 4).
bool sbuf_guard_load(const DescPlanInput& in, ValueId id, const IrInst& ins, uint32_t& off);

// The guards of a module, in the order their descriptors are first read; none for a descriptor a native buffer
// binding serves (`slot_covered`, by root key). None in the compute test shell, in a module with outlined functions
// or without the origin pass, and none at all where there would be more than 8 or they would guard more than 64
// loads (the fallbacks then cost more than the shared-limit path saves).
std::vector<SbufGuard> plan_sbuf_guards(const DescPlanInput& in,
                                        const std::function<bool(const std::string&)>& slot_covered);

// --- Words decoded once at the head of the body --------------------------------------------------------------------

// A root word whose decode is made once where the body begins, for every instruction that reads it.
struct SlotWord {
    std::string key; // root_word_key
    RootWord rw;
    uint32_t count = 0;
    bool in_loop = false;
};
// Decode word 3 at entry when at least three formatted access sites need the same dynamic format record.
std::vector<SlotWord> plan_fmt_records(const DescPlanInput& in);
// Decode an image's numeric class at entry when two or more accesses or one in a loop need word 1.
std::vector<SlotWord> plan_image_classes(const DescPlanInput& in);

// --- V# precompute -------------------------------------------------------------------------------------------------

// A scalar-buffer descriptor's decode (base, limit, alignment bit), made once instead of in each sibling block that
// reads through it: for a root descriptor read in three or more blocks none of which dominates the rest, at the
// module's first memory access when that is in the entry block (the eight most read); for a descriptor loaded by
// one UboLoad or SLoad and read in sibling blocks, where it is loaded. Likewise a format record loaded once and
// read in sibling blocks.
struct RootVsharp {
    RootWord rw0, rw1, rw2;
    bool need_align = false;  // a load of two dwords or more reads through it
    bool fact_stride = false; // the host's stride (0 counted as 1), where it gave one
    uint32_t eff_stride = 1;
    bool fact_al4 = false; // the host says the base is a multiple of 4
};
struct LoadVsharp {
    ValueId load = 0;
    uint8_t k0 = 0, k1 = 0, k2 = 0; // which of the load's words are the descriptor's words 0..2
    bool need_align = false;
};
struct LoadFmt {
    ValueId load = 0;
    uint8_t k3 = 0;
};
struct VsharpPlan {
    bool root_considered = false; // a root descriptor was read at all (whether or not any qualified)
    std::vector<RootVsharp> root;
    std::vector<LoadVsharp> loads;
    std::vector<LoadFmt> fmts;
};
struct DescPlan;
VsharpPlan plan_vsharp(const DescPlanInput& in, const DescPlan& made);

// --- A scalar-buffer load's descriptor decode ------------------------------------------------------------------------

// What is known of a scalar-buffer load before any of it is written: of its offset, of its descriptor's words, and
// from the host's facts about the descriptor (`bm`), which count for a load that is neither looked up nor coherent
// (`plain`).
struct SbufStatics {
    bool off_is_const = false;
    uint32_t off_c = 0;              // the constant offset, a multiple of 4
    uint64_t end64 = 0;              // off_c + the bytes read
    bool fact_extent_covers = false; // the host says the extent holds the load
    uint32_t fact_base_align = 1;    // the base alignment the host gives
    bool direct_fact_fast = false;   // ... and that the base is a multiple of 4: read in place, nothing tested
    bool stride_const = false;       // the stride is known, from word 1's bits or from the host
    uint32_t eff_stride = 1;         // that stride, 0 counted as 1
    uint32_t record_load_align = 0;  // nonzero when the complete dword-aligned load lies in one power-of-two record
    bool limit_const = false;        // and the record count: the limit is a constant
    uint64_t limit64 = 0;
    bool w0_aligned4 = false; // the base is known to be a multiple of 4
};
SbufStatics sbuf_statics(const IrModule& ir, const ResolvedBufMeta& bm, const IrInst& ins, bool plain);

// The way a scalar-buffer load goes, and what it reads of its descriptor on that way (`guarded`: it reads under an
// entry guard). A load no native binding serves forms an address from the descriptor's base. One that no host
// fact proves in extent and no entry guard covers also tests its offset against the descriptor's limit, and reads
// the descriptor's decode for that: the limit (count * stride as two words, and whether the high one is not zero)
// and whether the base is a multiple of 4. Base and decode are shared values: made at the first load that needs
// one, or ahead of the loads by the precompute plan (VsharpPlan), and read by every load in its block after it and
// in the blocks its block dominates.
struct SbufUse {
    bool address = false;      // forms an address from the base
    bool own_branch = false;   // ... in the fallback branch of a witnessed native binding: it reads a base or
                               // decode that is there and makes none for others
    bool direct = false;       // the host's facts hold the whole load in place: base + offset, nothing tested
    bool decode = false;       // reads the decode
    bool makes_decode = false; // ... and makes one where none is (a limit that is word 2 itself is not worth one)
    bool align = false;        // the decode it makes holds the alignment bit
    bool stride_const = false;
    uint32_t eff_stride = 1;
    uint32_t off_c = 0;      // `direct`: the constant offset,
    uint32_t base_align = 1; // and what is known of the base's alignment
    bool guarded = false;    // as given
    SbufStatics st;          // what all of it was decided from
    // A native binding serves the load whole (no address, nothing else set): the uniform block, or the storage
    // block.
    const struct CbvUboPlan* cbv = nullptr;
    const struct BufSsboPlan* ssbo = nullptr;
    const struct NativeSlotPlan* witness = nullptr; // `own_branch`: the witnessed binding
};
struct DescPlan;
SbufUse sbuf_use(const DescPlanInput& in, const DescPlan& plan, ValueId id, const IrInst& ins, bool guarded);

// --- A formatted buffer access's descriptor values ----------------------------------------------------------------

// What is known of a buffer access (BufLoad, BufStore, BufLoadFmt, BufStoreFmt, BufAtomic) before any of it is
// written, of the operands that decide which way it goes: its byte offset (the offset operand plus the
// instruction's own) and its second offset, and of its descriptor, from the words' bits and the host's facts.
// The part of them a buffer access's bounds test is decided from (V#: stride w1 29:16, NUM_RECORDS w2, OOB_SELECT
// w3 29:28): an offset's constant value or the most it can be, and whether the index is known inside the record
// count (`idx_known`) and the count known not zero (`m2_known`): 1 yes, 0 no, -1 not known.
struct BufBound {
    int mode_const = -1; // OOB_SELECT, where known
    bool stride_const = false;
    uint32_t stride_val = 0;
    bool boff_const = false;
    uint32_t boff_val = 0, boff_umax = ~0u;
    bool so_const = false;
    uint32_t so_val = 0, so_umax = ~0u;
    bool w2_const = false; // the record count is known (never under an exec that may be off: it then counts 0)
    uint32_t w2_val = 0;
    int8_t m2_known = -1, idx_known = -1;
    // Sets m2_known and idx_known from the count and the index.
    void know(bool bidx_zero, bool bidx_const, uint32_t bidx_val, uint32_t bidx_umax);
    // Whether the bytes up to `end` past the access's start are inside: 1, 0, or -1 where it takes a test.
    int8_t ok_const(uint64_t end) const;
};
struct BufStatics {
    BufBound bound;
    bool bidx_const = false, bidx_zero = false;
    uint32_t bidx_val = 0, bidx_umax = ~0u;
    bool boff_zero = false, so_zero = false;
    bool w1_const = false, w3_const = false;
    uint32_t w1_val = 0, w3_val = 0;
    int fmt_const = -1;          // the format, where known
    int dst_sel_const = -1;      // w3 11:0, where known
    bool fmt_from_fact = false;  // ... from the host
    bool from_meta_fact = false; // the host's facts added something to what the words' bits say
    bool exec_always_on = false;
    uint32_t w0_align = 1;
    bool off_align4 = false;     // index * stride + the offsets is a multiple of 4
    bool boff_so_align4 = false; // the two offsets' sum is
    uint32_t addr_align = 1;     // what is known of the address: the base's and the offsets'
};
BufStatics buf_statics(const IrModule& ir, std::span<const RootBufferMetaFact> facts, const IrInst& ins);

// The formatted loads of a module (not the 16-bit ones, nor those with a format of their own): past
// kFmtLoadsOutOfLine of them the general decode is a function each calls.
uint32_t fmt_load_sites(const IrModule& ir);
inline constexpr uint32_t kFmtLoadsOutOfLine = 1000;

// What a buffer access reads of its descriptor on the way it goes: the base (an access no native binding serves
// forms an address from it) and the format record's decode (a formatted access whose format is not known reads
// it). Each is a shared value, as a scalar-buffer load's are (SbufUse).
enum class DescRead : uint8_t {
    None,  // not read
    Taken, // read where one is there; the access is in a branch of its own (under its exec, in the fallback of a
           // witnessed binding, in one arm of two formats) and makes none for others
    Made,  // read, and made where none is
};
struct BufUse {
    DescRead base = DescRead::None, fmt = DescRead::None;
    bool witnessed = false; // the access is the fallback of a witnessed native binding (a branch the IR lacks)
    const struct BufSsboPlan* ssbo = nullptr; // a storage block serves the access whole (nothing else set)
    // The witnessed binding the access reads where the host named one (a storage block's for a buffer load and a
    // store with `witnessed`, a texel buffer's for a formatted access): what else is set is its way in the other
    // branch.
    const struct NativeSlotPlan* witness = nullptr;
    // A formatted access's way: a format of its own (the instruction's), one known format, one of two (each in an
    // arm of its own), read where it stands with the format record's decode, or the general function.
    enum class Fmt : uint8_t { None, Own, Known, OneOfTwo, Inline, Function } way = Fmt::None;
    uint8_t fmts[2] = {};
};
// `exec_branches`: an access under an exec that is not known set is written in a branch (always so where the
// module has the loop guard's variable).
struct DescPlan;
BufUse buf_use(const DescPlanInput& in, const DescPlan& plan, ValueId id, const IrInst& ins, bool guard_var,
               uint32_t fmt_sites);

// --- The whole plan ----------------------------------------------------------------------------------------------

struct DescPlan {
    std::vector<CbvUboPlan> cbv;
    std::vector<BufSsboPlan> ssbo;
    std::vector<NativeSlotPlan> native;
    std::vector<SbufGuard> guards;
    std::vector<SlotWord> fmt_records, image_classes;
    VsharpPlan vsharp;
    // Whether a native buffer binding serves the descriptor of a root key (words 0..2).
    bool slot_covered(const std::string& s3key) const;
};
DescPlan make_desc_plan(const DescPlanInput& in);

} // namespace xlat::ir::mem
