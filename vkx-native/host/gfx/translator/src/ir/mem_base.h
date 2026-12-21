// What a memory access's base is and whether it is looked up (design 5.13), asked of the IR alone: lower_buf.cpp
// places the lookups by these and the memory writer (spv_mem*.cpp, where they are defined until its parts move) makes
// its own by them.
#pragma once

#include "ir.h"
#include "known_bits.h"
#include "pass_origins.h"

#include <algorithm>
#include <span>
#include <string>
#include <vector>

namespace xlat::ir::mem {

// Whether a buffer/scalar-buffer access is proven host-written (safe for CBV/SSBO/guard/metadata promotion).
inline bool mem_op_is_direct_host(const IrModule& ir, bool direct_addresses, const IrInst& ins) {
    return ir.compute_shell || direct_addresses || (!ir.builder && (ins.flags & IF_RangeDirect) != 0);
}

// The value behind copies and bit casts of a word.
ValueId canon_copy(const IrModule& ir, ValueId v);
// The same for a descriptor's word 1, also behind whatever changes only its bits 31:16 (the stride and flags): bits
// 15:0 are the address's, so descriptors over one base share a base decode.
ValueId canon_addr_hi(const IrModule& ir, ValueId v);

// What is known of a word's bits (spv_mem_origin.cpp).
using KnownBits = ::xlat::ir::KnownBits32;
KnownBits known_bits(const IrModule& ir, ValueId v, int depth = 0, ValueId active_exec = 0, bool track_shl64 = false);
// The formats a descriptor's word 3 can name, where they are at most two constants (their count; 0: unknown).
int small_const_buf_fmts(const IrModule& ir, ValueId w3_ir, uint8_t out_fmts[2], int depth = 0);
// The largest value a word can take, by its known bits and interval.
uint32_t value_umax(const IrModule& ir, ValueId v, const KnownBits& kb, ValueId active_exec = 0);

// --- A global access (GlobalLoad / GlobalStore / GlobalAtomic) ---------------------------------------------------

// The geometry stage's driver record, when `hi` is its high word (0 otherwise): only its words at +0xb8..+0xbf are
// readable, by a scalar load.
ValueId driver_record_hi(const IrModule& ir, ValueId hi);

// The alignment proven for a global access's address (the low bits of saddr_lo + vaddr_lo + offset, or of vaddr_lo +
// offset).
inline uint32_t global_addr_align(const IrModule& ir, const IrInst& ins) {
    const ValueId act_exec = ins.extra.empty() ? 0 : ins.extra[0];
    const uint32_t off_al = pow2_align(uint32_t(ins.imm));
    const uint32_t v_al = known_bits(ir, ins.args[0], 0, act_exec, true).align_bytes();
    if (ins.flags & IF_HasSAddr)
        return std::min({known_bits(ir, ins.args[2], 0, act_exec, true).align_bytes(), v_al, off_al});
    return std::min(v_al, off_al);
}
// The same for a store. The compute test shell's constant address stands for one the test places anywhere.
inline uint32_t global_store_addr_align(const IrModule& ir, const IrInst& ins) {
    uint32_t c = 0;
    return ir.compute_shell && !(ins.flags & IF_HasSAddr) && ir.is_const32(ins.args[0], c) ? 1u
                                                                                           : global_addr_align(ir, ins);
}

// The origins a scalar pointer may have (design 5.2), from the IR's values: its moves are gone, so a root argument
// or a load is the value itself. pointer_origin stands in for the origin pass's fact (IrModule::mem_origins)
// where a load has none. spv_mem_origin.cpp.
enum class Origin { Unknown, TableOrResHeap, SmpHeap, Final, Code };
Origin pointer_origin(const IrModule& ir, ValueId lo, ValueId hi);

// Whether a global load may read the program's own words (a program that takes its own address reads them through
// the code table, never from memory): not when the address is proven to lie elsewhere.
inline bool global_load_reads_code(const IrModule& ir, const IrInst& ins) {
    const bool non_code =
        (ir.passes_run & Pass_Origins) ? (ins.flags & IF_NonCodeAddr) != 0 : prove_non_code_addr_standalone(ir, ins);
    return !non_code && ir.uses_getpc && ir.code_words;
}

// --- A descriptor's words, and what the host says of them --------------------------------------------------------

// A word of the root data: read from a uniform block at a constant offset (through a root argument's low bits, or
// not), a constant, or a root argument itself. Two loads of one such word are one value, so this is how a
// descriptor is told from another (spv_mem_origin.cpp).
struct RootWord {
    enum Kind : uint8_t { None = 0, Ubo, Const, RootArg };
    Kind kind = None;
    uint32_t blk = 0;     // Ubo block index 0..3
    ValueId root_arg = 0; // Entry(RootArg) ValueId (0 when blk == 3 or constant base)
    uint32_t val = 0;     // Ubo byte offset (with const base&63 folded in when !root_arg), or Const32 value
    bool operator==(const RootWord& o) const {
        return kind == o.kind && blk == o.blk && root_arg == o.root_arg && val == o.val;
    }
};
RootWord extract_root_word(const IrModule& ir, ValueId v);
std::string root_word_key(const RootWord& rw);
// Whether a root word can be read wherever the module's body is: its block exists and holds it, and the root
// argument it goes through is a live entry value.
bool root_word_readable(const IrModule& ir, const RootWord& rw);
// A descriptor word that is word `sub` of the load `load_id` (a UboLoad or SLoad): desc_word_key of its Extract.
std::string load_word_key(const IrModule& ir, ValueId load_id, uint32_t sub);
// A descriptor word's identity for sharing what is computed from it: its root word's where it has one.
std::string desc_word_key(const IrModule& ir, ValueId v);

// The host's facts about a root descriptor slot (xlat::RootBufferMetaFact: stride, bounds mode, format, a scalar
// extent, the base's alignment), and those that hold for the descriptor a buffer instruction's words name.
RootWord extract_spec_root_word(const IrModule& ir, ValueId v, int depth = 0);
bool extract_unique_root_dword_u16(const IrModule& ir, const RootWord& rw, uint16_t& out_dword);
bool buf_slot_has_unique_root_dword_origin(const IrModule& ir, uint8_t blk, uint16_t word_byte_offset,
                                           uint16_t expected_dword);
std::vector<RootBufferMetaFact> canonicalize_root_buffer_meta(std::span<const RootBufferMetaFact> facts);
RootBufferMetaFact lookup_root_buffer_meta(std::span<const RootBufferMetaFact> facts, uint8_t root_table,
                                           uint32_t byte_offset,
                                           uint16_t root_dword = RootBufferMetaFact::kAnyRootDword);
// Resolved per-use buffer metadata facts matched against a specific buffer instruction's SSA descriptor words.
struct ResolvedBufMeta {
    bool has_stride = false;
    bool has_oob_mode = false;
    bool has_format = false;
    bool has_scalar_extent = false;
    bool has_base_align = false;
    uint16_t stride = 0;
    uint8_t oob_mode = 0;
    uint8_t format = 0;
    uint8_t base_align = 1;
    uint64_t scalar_extent_min = 0;
};
ResolvedBufMeta resolve_buf_meta(const IrModule& ir, std::span<const RootBufferMetaFact> facts, ValueId w0_ir,
                                 ValueId w1_ir, ValueId w2_ir, ValueId w3_ir);

// Three or four dwords that start 4 past a multiple of 8 hold one aligned pair inside them, at words 1 and 2: read
// as a dword, a 64-bit pair, and a dword, they touch the same bytes and need no test at run time
// (Input::aligned_wide_loads; `align` the base's proven alignment, `off` the constant offset from it).
inline bool has_interior_pair(bool wide_loads, uint32_t m, uint32_t align, uint32_t off) {
    return wide_loads && m >= 3 && align >= 8 && (off & 7u) == 4;
}

} // namespace xlat::ir::mem
