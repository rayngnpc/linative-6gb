// Low_Lds: LdsRead / LdsWrite / LdsAtomic -> LowLds* (lower.h's contract; the forms tests/forms/u10_lds.py proves).
//
// What an RDNA2 ds_* instruction is, said in instructions:
//   - Its address is the lane's address plus the instruction's offset.
//   - An access outside the share reads 0 and writes nothing. Unless pass_lds proved the access inside
//     (IF_LdsInBounds), that is a LowLdsInside test, the address selected to 0 where it fails (a load is made in
//     every invocation and must never fault: spv_emit.h invariant 6), and the result selected to 0.
//   - A write or an atomic happens in the lanes exec names and only inside the share: its `pred`.
//   - The barrier pass_lds asks for (IF_LdsSync*) is an Op::Barrier of that scope before the access.
//   - A 16-bit access names the halfword at address >> 1; its d16_hi form reads into, or writes from, a register's
//     upper half.
//   - An 8-byte access is two dwords. Proven inside, it is one Low op (one test of `pred` for a write), carrying the
//     fact that the address is a multiple of 8 when it is; otherwise each dword is tested on its own.
#include "lower.h"

#include <algorithm>

namespace xlat::ir {

namespace {

struct LdsLower {
    LowBuilder& b;
    IrModule& m;
    const LowerOptions& o;
    Refusal& ref;
    const bool ring;

    bool fail(Reason r, const std::string& detail) {
        ref = {r, b.src().orig_pc, op_name(b.src().op), detail};
        return false;
    }
    ValueId put(Op op, Ty ty, std::initializer_list<ValueId> args, uint8_t sub = 0, uint64_t imm = 0,
                uint32_t flags = 0) {
        // shared memory another lane may have written: per-lane whatever the address is (ir.h 2: LdsRead)
        return op == Op::LowLdsLoad ? b.put(op, ty, Scope::Thread, args, sub, imm)
                                    : b.put(op, ty, args, sub, imm, flags);
    }
    ValueId c(uint32_t v) { return m.c32(v); }
    ValueId inside(ValueId a, uint8_t bytes) { return put(Op::LowLdsInside, Ty::B1, {a}, bytes); }
    ValueId clamp(ValueId ok, ValueId a) { return ok ? put(Op::Select, Ty::U32, {ok, a, c(0)}) : a; }
    ValueId both(ValueId p, ValueId q) { return !p ? q : !q ? p : put(Op::LAnd, Ty::B1, {p, q}); }

    // Whether address value `v` is proven a multiple of 8 (constants, shifts, masks and sums of such).
    bool multiple_of_8(ValueId v, int depth = 0) const {
        if (!v || v >= m.insts.size() || depth > 4)
            return false;
        const IrInst& vi = m.insts[v];
        uint32_t k = 0;
        switch (vi.op) {
        case Op::Const32:
            return (vi.imm & 7u) == 0;
        case Op::IShl:
            return m.is_const32(vi.args[1], k) && (k & 31u) >= 3u;
        case Op::IAnd:
            return (m.is_const32(vi.args[0], k) && (k & 7u) == 0) || (m.is_const32(vi.args[1], k) && (k & 7u) == 0);
        case Op::IAdd:
        case Op::ISub:
        case Op::IOr:
            return multiple_of_8(vi.args[0], depth + 1) && multiple_of_8(vi.args[1], depth + 1);
        default:
            return false;
        }
    }

    // A read of `bytes` (2 or 4) at `a`: 0 outside the share. `last`: the op itself becomes the read's last
    // instruction (and 0 is returned).
    ValueId read(ValueId a, uint8_t bytes, bool in_bounds, bool last = false) {
        if (in_bounds) {
            if (!last)
                return put(Op::LowLdsLoad, Ty::U32, {a}, bytes);
            b.finish(Op::LowLdsLoad, {a}, bytes);
            return 0;
        }
        const ValueId ok = inside(a, bytes);
        const ValueId v = put(Op::LowLdsLoad, Ty::U32, {clamp(ok, a)}, bytes), zero = c(0);
        if (!last)
            return put(Op::Select, Ty::U32, {ok, v, zero});
        b.finish(Op::Select, {ok, v, zero});
        return 0;
    }

    bool lower() {
        const IrInst& src = b.src();
        const bool in_bounds = (src.flags & IF_LdsInBounds) != 0;
        if (!(m.compute_shell || m.stage == Stage::compute || m.stage == Stage::mesh)) {
            if (!ring)
                return fail(Reason::unsupported_form, "a local data share outside a compute shell");
            if (src.op == Op::LdsAtomic || (src.op == Op::LdsWrite && src.sub == 2))
                return fail(Reason::unsupported_form, "a shared atomic or halfword write in the stage's ring");
        }
        if (!ring && (src.flags & (IF_LdsSyncWorkgroup | IF_LdsSyncSubgroup)))
            put(Op::Barrier, Ty::Void, {}, (src.flags & IF_LdsSyncWorkgroup) ? Barrier_Workgroup : Barrier_Subgroup, 0,
                src.flags & (IF_LdsSyncWorkgroup | IF_LdsSyncSubgroup));

        const uint32_t off = lds_offset(src.imm);
        const ValueId a = off ? put(Op::IAdd, Ty::U32, {src.args[0], c(off)}) : src.args[0];
        const uint64_t align8 =
            in_bounds && (off & 7u) == 0 && multiple_of_8(src.args[0]) ? kLowLdsAlign8 : uint64_t(0);
        const bool assume = in_bounds && !ring && o.caps.expect_assume && !o.loop_guard;

        if (src.op == Op::LdsRead) {
            // pass_lds's bound on a read is every lane's (pass_lds.cpp B1): a fact wherever the read stands
            if (assume && (src.sub == 2 || src.sub == 4 || src.sub == 8))
                put(Op::LowAssume, Ty::Void, {inside(a, src.sub)});
            switch (src.sub) {
            case 4:
                read(a, 4, in_bounds, true);
                return true;
            case 8:
                if (in_bounds) {
                    b.finish(Op::LowLdsLoad, {a}, 8, align8);
                } else { // each dword on its own
                    const ValueId lo = read(a, 4, false);
                    b.finish(Op::LowTuple, {lo, read(put(Op::IAdd, Ty::U32, {a, c(4)}), 4, false)});
                }
                return true;
            case 2:
                if (lds_d16_hi(src.imm)) { // into the upper half, the register's lower half kept
                    const ValueId h = read(a, 2, in_bounds);
                    b.finish(Op::IOr,
                             {put(Op::IAnd, Ty::U32, {src.args[2], c(0xffff)}), put(Op::IShl, Ty::U32, {h, c(16)})});
                } else {
                    read(a, 2, in_bounds, true);
                }
                return true;
            default:
                return fail(Reason::unsupported_form, "LDS read of " + std::to_string(src.sub) + " bytes");
            }
        }

        // A write or an atomic: in the lanes on. Its bound is those lanes' only (pass_lds.cpp B1 takes a write's
        // address in its active lanes), so the fact an assume states is `pred` implies inside.
        bool on = false;
        const ValueId exec = src.args[3] && !(m.is_const_bool(src.args[3], on) && on) ? src.args[3] : 0;
        auto state_bound = [&](uint8_t bytes) {
            if (!assume)
                return;
            const ValueId ok = inside(a, bytes);
            put(Op::LowAssume, Ty::Void, {exec ? put(Op::LOr, Ty::B1, {put(Op::LNot, Ty::B1, {exec}), ok}) : ok});
        };

        if (src.op == Op::LdsWrite) {
            switch (src.sub) {
            case 4: {
                state_bound(4);
                const ValueId ok = in_bounds ? 0 : inside(a, 4);
                b.finish(Op::LowLdsStore, {a, src.args[1], 0, both(exec, ok)}, 4);
                return true;
            }
            case 8: {
                if (in_bounds) {
                    state_bound(8);
                    b.finish(Op::LowLdsStore, {a, src.args[1], src.args[2], exec}, 8, align8);
                    return true;
                }
                const ValueId ok0 = inside(a, 4);
                put(Op::LowLdsStore, Ty::Void, {a, src.args[1], 0, both(exec, ok0)}, 4);
                const ValueId a4 = put(Op::IAdd, Ty::U32, {a, c(4)});
                const ValueId ok1 = inside(a4, 4);
                b.finish(Op::LowLdsStore, {a4, src.args[2], 0, both(exec, ok1)}, 4);
                return true;
            }
            case 2: {
                state_bound(2);
                const ValueId half = lds_d16_hi(src.imm) ? put(Op::ILShr, Ty::U32, {src.args[1], c(16)}) : src.args[1];
                const ValueId ok = in_bounds ? 0 : inside(a, 2);
                b.finish(Op::LowLdsStore, {a, half, 0, both(exec, ok)}, 2);
                return true;
            }
            default:
                return fail(Reason::unsupported_form, "LDS write of " + std::to_string(src.sub) + " bytes");
            }
        }

        if (((src.imm >> 40) & 0xffu) != 4)
            return fail(Reason::unsupported_form, "LDS atomic other than 32-bit");
        const AtomicOp aop = AtomicOp(src.sub);
        if (aop == AtomicOp::FMin || aop == AtomicOp::FMax || aop > AtomicOp::CmpSwap)
            return fail(Reason::unsupported_form, "LDS float atomic");
        state_bound(4);
        const ValueId ok = in_bounds ? 0 : inside(a, 4);
        b.finish(Op::LowLdsAtomic, {a, src.args[1], aop == AtomicOp::CmpSwap ? src.args[2] : 0, both(exec, ok)},
                 src.sub);
        return true;
    }
};

bool is_lds_op(const IrInst& ins) {
    return ins.op == Op::LdsRead || ins.op == Op::LdsWrite || ins.op == Op::LdsAtomic;
}

struct LdsState {
    const LowerOptions& opts;
    Refusal& ref;
    bool ring;
};

} // namespace

bool lower_lds_wanted(const IrModule& m) {
    for (const IrBlock& blk : m.blocks)
        for (ValueId id : blk.body)
            if (!(m.insts[id].flags & IF_Dead) && is_lds_op(m.insts[id]))
                return true;
    return false;
}

bool lower_lds(IrModule& m, const LowerOptions& opts, Refusal& ref) {
    LdsState st{opts, ref, lds_is_ring(m)};
    if (!lower_blocks(
            m, is_lds_op,
            [](LowBuilder& b, void* p) {
                const LdsState& s = *static_cast<LdsState*>(p);
                return LdsLower{b, b.module(), s.opts, s.ref, s.ring}.lower();
            },
            &st))
        return false;
    m.low_families |= Low_Lds;
    return true;
}

} // namespace xlat::ir
