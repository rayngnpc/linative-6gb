// High -> Low lowering: the builder every family writes through and the families' dispatch (lower.h).
#include "lower.h"

#include <algorithm>

namespace xlat::ir {

ValueId LowBuilder::make(BlockId blk, const IrInst& like, Op op, Ty ty, std::initializer_list<ValueId> args,
                         uint8_t sub, uint64_t imm, uint8_t nresults) {
    IrInst n;
    n.op = op;
    n.ty = ty;
    n.sub = sub;
    n.imm = imm;
    n.nresults = nresults;
    n.block = blk;
    n.orig_pc = like.orig_pc;
    n.fp_mode = like.fp_mode;
    n.scope = ty == Ty::Void ? Scope::Thread : Scope::Global;
    size_t k = 0;
    for (ValueId a : args) {
        n.args[k++] = a;
        if (a && ty != Ty::Void)
            n.scope = std::min(n.scope, m_.insts[a].scope);
    }
    const ValueId id = ValueId(m_.insts.size());
    m_.insts.push_back(n);
    return id;
}

ValueId LowBuilder::put(Op op, Ty ty, std::initializer_list<ValueId> args, uint8_t sub, uint64_t imm, uint32_t flags) {
    const ValueId id = make(blk_, src_, op, ty, args, sub, imm);
    m_.insts[id].flags = flags;
    body_.push_back(id);
    return id;
}

ValueId LowBuilder::put(Op op, Ty ty, Scope scope, std::initializer_list<ValueId> args, uint8_t sub, uint64_t imm) {
    const ValueId id = put(op, ty, args, sub, imm);
    m_.insts[id].scope = scope;
    return id;
}

ValueId LowBuilder::put(Op op, Ty ty, std::initializer_list<ValueId> args, const std::vector<ValueId>& extra,
                        uint8_t sub, uint64_t imm, uint8_t nresults) {
    const ValueId id = put(op, ty, args, sub, imm);
    IrInst& n = m_.insts[id];
    n.nresults = nresults;
    n.extra = extra;
    for (ValueId a : extra)
        if (a && ty != Ty::Void)
            n.scope = std::min(n.scope, m_.insts[a].scope);
    return id;
}

void LowBuilder::finish(Op op, std::initializer_list<ValueId> args, uint8_t sub, uint64_t imm) {
    if (detached_) {
        IrInst n;
        n.op = op;
        n.ty = src_.ty;
        n.nresults = src_.nresults;
        n.sub = sub;
        n.imm = imm;
        n.block = blk_;
        n.orig_pc = src_.orig_pc;
        n.fp_mode = src_.fp_mode;
        n.scope = src_.scope;
        size_t k = 0;
        for (ValueId a : args)
            n.args[k++] = a;
        made_ = ValueId(m_.insts.size());
        m_.insts.push_back(std::move(n));
        body_.push_back(made_);
        return;
    }
    IrInst& n = m_.insts[id_];
    n.op = op;
    n.sub = sub;
    n.imm = imm;
    n.flags = 0;
    n.extra.clear();
    std::fill(std::begin(n.args), std::end(n.args), 0);
    size_t k = 0;
    for (ValueId a : args)
        n.args[k++] = a;
    body_.push_back(id_);
}

void LowBuilder::finish(Op op, std::initializer_list<ValueId> args, std::vector<ValueId> extra, uint8_t sub,
                        uint64_t imm) {
    finish(op, args, sub, imm);
    m_.insts[detached_ ? made_ : id_].extra = std::move(extra);
}

void LowBuilder::keep() {
    body_.push_back(id_);
}

void LowBuilder::finish_as(Op op, uint64_t imm_bits) {
    IrInst& n = m_.insts[id_];
    n.op = op;
    n.imm |= imm_bits;
    body_.push_back(id_);
}

bool lower_blocks(IrModule& m, bool (*wants)(const IrInst&), bool (*lower)(LowBuilder&, void*), void* state) {
    LowBuilder b(m);
    const auto chosen = [&](ValueId id) { return !(m.insts[id].flags & IF_Dead) && wants(m.insts[id]); };
    for (BlockId blk = 0; blk < m.blocks.size(); blk++) {
        if (std::none_of(m.blocks[blk].body.begin(), m.blocks[blk].body.end(), chosen))
            continue;
        const std::vector<ValueId> old = std::move(m.blocks[blk].body);
        b.blk_ = blk;
        b.body_.clear();
        b.body_.reserve(old.size() + 16);
        for (ValueId id : old) {
            if (!chosen(id)) {
                b.body_.push_back(id);
                continue;
            }
            b.id_ = id;
            b.src_ = m.insts[id];
            if (!lower(b, state))
                return false;
        }
        m.blocks[blk].body = std::move(b.body_);
    }
    return true;
}

bool lower_to_low(IrModule& m, const LowerOptions& opts, Refusal& ref) {
    // What the module was before (IrModule::low_from): the caller's where it kept one, else a copy taken here.
    if (!m.low_from)
        m.low_from = std::make_shared<const IrModule>(m);
    const bool want_lds = lower_lds_wanted(m);
    const bool want_buf = lower_buf_wanted(m, opts);
    const bool want_img = lower_img_wanted(m);
    if (want_buf || want_img)
        plan_descriptors(m, opts);
    if (want_lds && !lower_lds(m, opts, ref))
        return false;
    if (want_buf && !lower_buf(m, opts, ref))
        return false;
    if (want_img && !lower_img(m, opts, ref))
        return false;
    return true;
}

} // namespace xlat::ir
