// High -> Low lowering: a family's machine-semantic ops become Low ops (ir.h, `is_low`) and ordinary scalar ops.
//
// A lowering says what the target must do, in instructions: a bounds test is an ICmp-class op, an address clamp a
// Select, the invocations an effect happens in a `pred` operand. How SPIR-V spells a Low op, and which of a target's
// capabilities it uses for that, is spv_serialize.cpp's alone, so one lowered module serializes for every device.
//
// The contract every family's lowering keeps:
//   - In place. A lowered op keeps its ValueId and type, so its users and every per-value fact (WaveModeDecision's
//     tables, mem_origins, quad identities) stay valid; the instructions it needs go before it in its own block. No
//     block is added, removed or reordered, so the Cfg and the Structure made from it still describe the module.
//   - Two ways are two arms. An op that goes one of two ways by a value only the running program has (the host
//     named a native binding or did not; the lane's exec holds or does not) is a selection inside its block:
//     LowIf .. LowElse .. LowEndIf, each way's ordinary instructions in its arm, the op their LowMerge (ir.h).
//     Nothing of the way not taken is computed. What stands ahead of the selection is what both arms read, and
//     the few values the post-emission pass merges across accesses only from there (measured: lower_buf.cpp,
//     lower_witnessed).
//   - Whole. After a family is lowered none of its High ops is live (IrModule::low_families; verify_ir() checks), and
//     every refusal its old writer made is made here, by the same reason.
//   - Run once, after every pass that reads the family's High ops: today at the head of emission, once the stage's
//     wave-mode rule has read the module (spv_emit_core.cpp). It moves before structure() with the passes that then
//     read Low ops instead.
#pragma once

#include "ir.h"

#include "../cfg.h"

#include <xlat/native_buffer_abi.h>

#include <initializer_list>
#include <span>
#include <vector>

namespace xlat::ir {

struct LowerOptions {
    TargetCaps caps; // a fact is recorded only where the target has a use for it (LowAssume)
    // A loop guard may leave a loop early (Input::loop_guard, loop_guard_faults): a bound a pass proved from the
    // loop's own exit test then no longer holds after it, so no LowAssume is made from one.
    bool loop_guard = false;
    // The module has the loop guard's variable (spv_emit_core.cpp, has_loop_guard_var): every access under an exec
    // is then written in a branch that also tests it.
    bool loop_guard_var = false;
    // Low_Buf: which addresses are looked up (EmitOptions' switches of the same names), and the body's graph (its
    // loops; the module's blocks are its blocks).
    bool direct_addresses = false;
    const Cfg* cfg = nullptr;
    // Low_Buf's descriptor plan (desc_plan.h): the switches, the host's facts and the device's native buffer
    // abilities it reads (EmitOptions' of the same names).
    bool aligned_wide_loads = false;
    bool auto_cbv_ubo = false, auto_buf_ssbo = false, has_buffer_profile = false;
    std::span<const RootBufferMetaFact> buf_meta_facts;
    std::span<const CbvUboFact> cbv_ubo_slots;
    std::span<const BufSsboFact> buf_ssbo_slots;
    native_buf::NativeBufferCaps native_buffer_caps;
    // Low_Img: what the analysis of an image descriptor's words reads besides the instructions (spv_image_class.h,
    // WordScope): the host's class/meta facts, device implicit-LOD capability, and the wave mode.
    std::span<const RootImageClassFact> image_class_facts;
    std::span<const RootImageMetaFact> image_meta_facts;
    bool independent_lanes = false, lockstep_lanes = false;
    bool device_quad_divergent_implicit_lod = false;
    bool unwritten_sampler_faults = false;
};

// Lowers all memory families (LDS, buffer/global, image) of `m` to the Low dialect. False, with `ref` set, when the
// program uses a form a family has no Low op for.
bool lower_to_low(IrModule& m, const LowerOptions& opts, Refusal& ref);

// The one way a lowering writes instructions. No family touches an instruction's operand storage itself, so that
// storage can change under every lowering at once; and the contract above (in place, in the op's own block, the op's
// ValueId kept) is kept here rather than by each family.
class LowBuilder {
  public:
    explicit LowBuilder(IrModule& m) : m_(m) {}
    IrModule& module() { return m_; }
    ValueId id() const { return id_; } // the op being lowered
    // The op being lowered, as it was (a copy: the module's instructions move as new ones are added).
    const IrInst& src() const { return src_; }
    // A new instruction before the op, in its block, at its byte offset. Its scope is the narrowest of its
    // operands' (`scope` overrides: a load of memory another lane writes is per-lane whatever its address is).
    ValueId put(Op op, Ty ty, std::initializer_list<ValueId> args, uint8_t sub = 0, uint64_t imm = 0,
                uint32_t flags = 0);
    ValueId put(Op op, Ty ty, Scope scope, std::initializer_list<ValueId> args, uint8_t sub = 0, uint64_t imm = 0);
    // The same with variable operands after the fixed ones (`nresults`: a Tuple's elements).
    ValueId put(Op op, Ty ty, std::initializer_list<ValueId> args, const std::vector<ValueId>& extra, uint8_t sub,
                uint64_t imm, uint8_t nresults = 1);
    // The op itself becomes `op`: the last instruction of its lowering, under its own ValueId, type and scope.
    void finish(Op op, std::initializer_list<ValueId> args, uint8_t sub = 0, uint64_t imm = 0);
    void finish(Op op, std::initializer_list<ValueId> args, std::vector<ValueId> extra, uint8_t sub, uint64_t imm);
    // The op stays what it is.
    void keep();
    // The op becomes `op` with every operand, flag and count it has, and `imm_bits` added to its immediate: an
    // access whose way is decided whole and whose operands are that way's.
    void finish_as(Op op, uint64_t imm_bits);
    // Between these, `finish` makes a new instruction of the op's type and scope instead of turning the op into
    // it, and `end_detached` returns it: a lowering that puts the op's ways in the arms of a selection (LowIf)
    // makes each way as it would alone, then the op their LowMerge.
    void begin_detached() { detached_ = true, made_ = 0; }
    ValueId end_detached() {
        detached_ = false;
        return made_;
    }
    bool detached() const { return detached_; }
    ValueId made() const { return made_; } // the last one made, while detached
    ValueId c32(uint32_t v) { return m_.c32(v); }

    // A value planned for several blocks has its id before any block is rewritten: `make` creates the instruction
    // (in `blk`, with `like`'s byte offset and rounding mode, its scope the narrowest of its operands') without
    // putting it in a body; `place` puts it before the op being lowered; `append` puts it at the end of its block's
    // body (before the terminator), outside lower_blocks.
    ValueId make(BlockId blk, const IrInst& like, Op op, Ty ty, std::initializer_list<ValueId> args, uint8_t sub = 0,
                 uint64_t imm = 0, uint8_t nresults = 1);
    void place(ValueId id) { body_.push_back(id); }
    void append(ValueId id) { m_.blocks[m_.insts[id].block].body.push_back(id); }
    // `ids` (made for `blk`) at the head of its body, outside lower_blocks: what holds for the whole body.
    void prepend(BlockId blk, const std::vector<ValueId>& ids) {
        m_.blocks[blk].body.insert(m_.blocks[blk].body.begin(), ids.begin(), ids.end());
    }

  private:
    friend bool lower_blocks(IrModule&, bool (*)(const IrInst&), bool (*)(LowBuilder&, void*), void*);
    IrModule& m_;
    BlockId blk_ = 0;
    ValueId id_ = 0;
    IrInst src_;
    bool detached_ = false;
    ValueId made_ = 0;
    std::vector<ValueId> body_;
};

// Rebuilds the body of every block that holds a live instruction `wants` selects (the outlined functions' blocks
// too), calling `lower` with the builder standing at each such instruction; the others are kept as they are.
// False as soon as `lower` refuses.
bool lower_blocks(IrModule& m, bool (*wants)(const IrInst&), bool (*lower)(LowBuilder&, void*), void* state);

// The families (each in lower_<family>.cpp), called by lower_to_low.
bool lower_lds(IrModule& m, const LowerOptions& opts, Refusal& ref);
bool lower_lds_wanted(const IrModule& m);
bool lower_buf(IrModule& m, const LowerOptions& opts, Refusal& ref);
bool lower_img(IrModule& m, const LowerOptions& opts, Refusal& ref);
// Whether lower_img has anything to look at in `m` (a native shell's image accesses).
bool lower_img_wanted(const IrModule& m);
// A word of the root data as a value in the entry block: the constant or root argument it is, or a read of its
// block (LowRootWord), which goes into `made`.
namespace mem {
struct RootWord;
}
ValueId low_root_word(LowBuilder& b, IrModule& m, const mem::RootWord& rw, std::vector<ValueId>& made);
// Low_Buf's descriptor plan for `m` (IrModule::low_desc_plan), made before any family changes an op its planners
// read (a global store, a barrier).
void plan_descriptors(IrModule& m, const LowerOptions& opts);
// Whether direct-buffer planning promotes at least one CBV UBO or BUF SSBO slot for `m` under `opts`.
bool has_promoted_direct_buffer_slots(const IrModule& m, const LowerOptions& opts);
// Whether lower_buf would change `m` (a module it would not is emitted as it is, without the copy lowering takes).
bool lower_buf_wanted(const IrModule& m, const LowerOptions& opts);

// The export and geometry stages' local data share is the ring: an invocation's own array, which the stage interface
// orders (shell_geometry.cpp). No other invocation shares a word of it, so it takes no barrier and no atomic.
inline bool lds_is_ring(const IrModule& ir) {
    return !ir.compute_shell && (ir.stage == Stage::export_vertex || ir.stage == Stage::geometry);
}

} // namespace xlat::ir
