// The lifter (ir_lift.cpp): memory: buffer and global loads, stores and atomics, LDS, images and BVH, interpolation
// and export.
#include "ir_lift_impl.h"

namespace xlat::ir::lift {

using namespace xlat::isa;

// U6 Buffer & Global Memory: 1 lifted, 0 refused, -1 not this family's.
int Lifter::lift_buffer(BlockId b, const Inst& i) {
    const uint16_t op = i.op;
    const Cfg::Block& B = g.blocks[b];
    (void)B;
    switch (op) {
    case I_buffer_load_dword:
    case I_buffer_load_dwordx2:
    case I_buffer_load_dwordx3:
    case I_buffer_load_dwordx4:
    case I_buffer_load_ushort:
    case I_buffer_store_dword:
    case I_buffer_store_dwordx2:
    case I_buffer_store_dwordx3:
    case I_buffer_store_dwordx4:
    case I_buffer_store_short:
    case I_buffer_load_format_x:
    case I_buffer_load_format_xy:
    case I_buffer_load_format_xyz:
    case I_buffer_load_format_xyzw:
    case I_buffer_load_format_d16_x:
    case I_buffer_load_format_d16_xyzw:
    case I_tbuffer_load_format_x:
    case I_tbuffer_load_format_xy:
    case I_tbuffer_load_format_xyz:
    case I_tbuffer_load_format_xyzw:
    case I_buffer_store_format_xyzw:
    case I_buffer_store_format_d16_xyzw: {
        if (i.buf_lds() || i.buf_tfe())
            return fail(Reason::unsupported_form, &i, "buffer lds or tfe modifier");
        m.uses_psb = true;
        const bool is_store =
            (op == I_buffer_store_dword || op == I_buffer_store_dwordx2 || op == I_buffer_store_dwordx3 ||
             op == I_buffer_store_dwordx4 || op == I_buffer_store_short || op == I_buffer_store_format_xyzw ||
             op == I_buffer_store_format_d16_xyzw);
        const bool is_tbuf = (op == I_tbuffer_load_format_x || op == I_tbuffer_load_format_xy ||
                              op == I_tbuffer_load_format_xyz || op == I_tbuffer_load_format_xyzw);
        const bool is_fmt = is_tbuf || op == I_buffer_load_format_x || op == I_buffer_load_format_xy ||
                            op == I_buffer_load_format_xyz || op == I_buffer_load_format_xyzw ||
                            op == I_buffer_load_format_d16_x || op == I_buffer_load_format_d16_xyzw ||
                            op == I_buffer_store_format_xyzw || op == I_buffer_store_format_d16_xyzw;
        const bool is_d16 = (op == I_buffer_load_format_d16_x || op == I_buffer_load_format_d16_xyzw ||
                             op == I_buffer_store_format_d16_xyzw);
        const bool is_short = (op == I_buffer_load_ushort || op == I_buffer_store_short);
        const int n =
            (op == I_buffer_load_dword || op == I_buffer_store_dword || is_short || op == I_buffer_load_format_x ||
             op == I_buffer_load_format_d16_x || op == I_tbuffer_load_format_x)
                ? 1
            : (op == I_buffer_load_dwordx2 || op == I_buffer_store_dwordx2 || op == I_buffer_load_format_xy ||
               op == I_tbuffer_load_format_xy)
                ? 2
            : (op == I_buffer_load_dwordx3 || op == I_buffer_store_dwordx3 || op == I_buffer_load_format_xyz ||
               op == I_tbuffer_load_format_xyz)
                ? 3
                : 4;
        const int nregs = is_d16 ? (n + 1) / 2 : n;
        ValueId vidx = m.c32(0), voff = m.c32(0);
        if (i.buf_idxen() && i.buf_offen()) {
            vidx = read_u32(b, i.src[0]);
            voff = read_u32(b, i.src[0] + 1);
        } else if (i.buf_idxen())
            vidx = read_u32(b, i.src[0]);
        else if (i.buf_offen())
            voff = read_u32(b, i.src[0]);
        ValueId soff = src32(b, i, i.src[2]);
        IrInst mem;
        mem.op = is_fmt ? (is_store ? Op::BufStoreFmt : Op::BufLoadFmt) : (is_store ? Op::BufStore : Op::BufLoad);
        mem.ty = is_store ? Ty::Void : Ty::Tuple;
        mem.sub = uint8_t(n);
        mem.nresults = uint8_t(is_store ? 0 : nregs);
        mem.flags = uint16_t((is_d16 ? IF_D16 : 0) | (is_short ? IF_Short16 : 0) | (i.buf_idxen() ? IF_IdxEn : 0) |
                             (i.buf_offen() ? IF_OffEn : 0) | (i.buf_glc() ? IF_Glc : 0) | (i.buf_dlc() ? IF_Dlc : 0));
        mem.imm = uint64_t(i.buf_offset()) | (is_tbuf ? ((uint64_t(i.tbuf_format()) << 32) | (1ull << 40)) : 0ull);
        for (int k = 0; k < 4; k++)
            mem.args[k] = src32(b, i, uint16_t(i.src[1] + k));
        mem.extra = {vidx, voff, soff, exec_lane_bit(b, i.off)};
        if (is_store) {
            for (int k = 0; k < nregs; k++)
                mem.extra.push_back(read_u32(b, i.dst + k));
            emit(b, std::move(mem), i.off);
        } else {
            if (op == I_buffer_load_format_d16_x)
                mem.extra.push_back(read_u32(b, i.dst));
            ValueId tid = emit(b, std::move(mem), i.off);
            for (int k = 0; k < nregs; k++)
                vout(b, i, uint16_t(i.dst + k), un(b, Op::Extract, Ty::U32, tid, i.off, uint8_t(k)), false);
        }
        return true;
    }
    case I_global_load_dword:
    case I_global_load_dwordx2:
    case I_global_load_dwordx3:
    case I_global_load_dwordx4:
    case I_global_load_ushort:
    case I_global_store_dword:
    case I_global_store_dwordx2:
    case I_global_store_dwordx3:
    case I_global_store_dwordx4: {
        m.uses_psb = true;
        const bool is_store = (op == I_global_store_dword || op == I_global_store_dwordx2 ||
                               op == I_global_store_dwordx3 || op == I_global_store_dwordx4);
        const bool is_short = (op == I_global_load_ushort);
        const int n = (op == I_global_load_dword || op == I_global_store_dword || is_short) ? 1
                      : (op == I_global_load_dwordx2 || op == I_global_store_dwordx2)       ? 2
                      : (op == I_global_load_dwordx3 || op == I_global_store_dwordx3)       ? 3
                                                                                            : 4;
        const bool has_saddr = (i.src[2] != kNone && i.src[2] != kNull && i.src[2] < 126);
        IrInst mem;
        mem.op = is_store ? Op::GlobalStore : Op::GlobalLoad;
        mem.ty = is_store ? Ty::Void : Ty::Tuple;
        mem.sub = uint8_t(n);
        mem.nresults = uint8_t(is_store ? 0 : n);
        mem.flags = uint16_t((has_saddr ? IF_HasSAddr : 0) | (is_short ? IF_Short16 : 0) | (i.flat_glc() ? IF_Glc : 0) |
                             (i.flat_dlc() ? IF_Dlc : 0));
        mem.imm = uint64_t(uint32_t(i.flat_offset()));
        mem.args[0] = read_u32(b, i.src[0]);
        mem.args[1] = has_saddr ? m.c32(0) : read_u32(b, i.src[0] + 1);
        mem.args[2] = has_saddr ? src32(b, i, i.src[2]) : m.c32(0);
        mem.args[3] = has_saddr ? src32(b, i, uint16_t(i.src[2] + 1)) : m.c32(0);
        mem.extra.push_back(exec_lane_bit(b, i.off));
        if (is_store) {
            for (int k = 0; k < n; k++)
                mem.extra.push_back(read_u32(b, i.src[1] + k));
            emit(b, std::move(mem), i.off);
        } else {
            ValueId tid = emit(b, std::move(mem), i.off);
            for (int k = 0; k < n; k++)
                vout(b, i, uint16_t(i.dst + k), un(b, Op::Extract, Ty::U32, tid, i.off, uint8_t(k)), false);
        }
        return true;
    }

    default:
        return -1;
    }
}

// U7 Buffer & Global Atomics: 1 lifted, 0 refused, -1 not this family's.
int Lifter::lift_atomic(BlockId b, const Inst& i) {
    const uint16_t op = i.op;
    const Cfg::Block& B = g.blocks[b];
    (void)B;
    switch (op) {
    case I_buffer_atomic_add:
    case I_buffer_atomic_or:
    case I_buffer_atomic_and:
    case I_buffer_atomic_umin:
    case I_buffer_atomic_umax:
    case I_buffer_atomic_smin:
    case I_buffer_atomic_smax:
    case I_buffer_atomic_swap:
    case I_buffer_atomic_cmpswap: {
        if (i.buf_lds() || i.buf_tfe())
            return fail(Reason::unsupported_form, &i, "buffer atomic lds or tfe modifier");
        m.uses_psb = true;
        const bool is_cmp = (op == I_buffer_atomic_cmpswap);
        const bool glc = i.buf_glc() != 0;
        AtomicOp aop = op == I_buffer_atomic_add    ? AtomicOp::Add
                       : op == I_buffer_atomic_or   ? AtomicOp::Or
                       : op == I_buffer_atomic_and  ? AtomicOp::And
                       : op == I_buffer_atomic_umin ? AtomicOp::UMin
                       : op == I_buffer_atomic_umax ? AtomicOp::UMax
                       : op == I_buffer_atomic_smin ? AtomicOp::SMin
                       : op == I_buffer_atomic_smax ? AtomicOp::SMax
                       : op == I_buffer_atomic_swap ? AtomicOp::Swap
                                                    : AtomicOp::CmpSwap;
        ValueId vidx = m.c32(0), voff = m.c32(0);
        if (i.buf_idxen() && i.buf_offen()) {
            vidx = read_u32(b, i.src[0]);
            voff = read_u32(b, i.src[0] + 1);
        } else if (i.buf_idxen())
            vidx = read_u32(b, i.src[0]);
        else if (i.buf_offen())
            voff = read_u32(b, i.src[0]);
        IrInst at;
        at.op = Op::BufAtomic;
        at.ty = glc ? Ty::Tuple : Ty::Void;
        at.sub = uint8_t(aop);
        at.nresults = glc ? 1 : 0;
        at.flags = uint16_t((glc ? IF_Glc : 0) | (i.buf_idxen() ? IF_IdxEn : 0) | (i.buf_offen() ? IF_OffEn : 0));
        at.imm = i.buf_offset();
        for (int k = 0; k < 4; k++)
            at.args[k] = src32(b, i, uint16_t(i.src[1] + k));
        at.extra = {vidx, voff, src32(b, i, i.src[2]), exec_lane_bit(b, i.off), read_u32(b, i.dst)};
        if (is_cmp)
            at.extra.push_back(read_u32(b, i.dst + 1));
        ValueId tid = emit(b, std::move(at), i.off);
        if (glc)
            vout(b, i, un(b, Op::Extract, Ty::U32, tid, i.off, 0), false);
        return true;
    }
    case I_global_atomic_add:
    case I_global_atomic_sub:
    case I_global_atomic_fmin:
    case I_global_atomic_fmax: {
        m.uses_psb = true;
        const bool glc = i.flat_glc() != 0;
        const bool has_saddr = (i.src[2] != kNone && i.src[2] != kNull && i.src[2] < 126);
        AtomicOp aop = op == I_global_atomic_add    ? AtomicOp::Add
                       : op == I_global_atomic_sub  ? AtomicOp::Sub
                       : op == I_global_atomic_fmin ? AtomicOp::FMin
                                                    : AtomicOp::FMax;
        IrInst at;
        at.op = Op::GlobalAtomic;
        at.ty = glc ? Ty::Tuple : Ty::Void;
        at.sub = uint8_t(aop);
        at.nresults = glc ? 1 : 0;
        at.flags = uint16_t((glc ? IF_Glc : 0) | (has_saddr ? IF_HasSAddr : 0));
        at.imm = uint64_t(uint32_t(i.flat_offset()));
        at.args[0] = read_u32(b, i.src[0]);
        at.args[1] = has_saddr ? m.c32(0) : read_u32(b, i.src[0] + 1);
        at.args[2] = has_saddr ? src32(b, i, i.src[2]) : m.c32(0);
        at.args[3] = has_saddr ? src32(b, i, uint16_t(i.src[2] + 1)) : m.c32(0);
        at.extra = {exec_lane_bit(b, i.off), read_u32(b, i.src[1])};
        ValueId tid = emit(b, std::move(at), i.off);
        if (glc)
            vout(b, i, un(b, Op::Extract, Ty::U32, tid, i.off, 0), false);
        return true;
    }

    default:
        return -1;
    }
}

// U10 LDS (ALL 22 ops with EXACT byte widths for R4!): 1 lifted, 0 refused, -1 not this family's.
int Lifter::lift_lds(BlockId b, const Inst& i) {
    const uint16_t op = i.op;
    const Cfg::Block& B = g.blocks[b];
    (void)B;
    switch (op) {
    case I_ds_read_b32:
    case I_ds_read_b64:
    case I_ds_read2_b32:
    case I_ds_read2st64_b32:
    case I_ds_read_u16:
    case I_ds_read_u16_d16_hi: {
        if (i.ds_gds())
            return fail(Reason::unsupported_form, &i, "GDS");
        m.uses_lds = true;
        ValueId addr = read_u32(b, i.src[0]);
        ValueId eb = exec_lane_bit(b, i.off);
        if (op == I_ds_read2_b32 || op == I_ds_read2st64_b32) {
            const uint32_t st = (op == I_ds_read2st64_b32) ? 256u : 4u;
            IrInst r0;
            r0.op = Op::LdsRead;
            r0.ty = Ty::U32;
            r0.sub = 4;
            r0.args[0] = addr;
            r0.args[1] = eb;
            r0.imm = uint32_t(i.ds_offset0()) * st;
            IrInst r1;
            r1.op = Op::LdsRead;
            r1.ty = Ty::U32;
            r1.sub = 4;
            r1.args[0] = addr;
            r1.args[1] = eb;
            r1.imm = uint32_t(i.ds_offset1()) * st;
            ValueId v0 = emit(b, std::move(r0), i.off), v1 = emit(b, std::move(r1), i.off);
            vout(b, i, i.dst, v0, false);
            vout(b, i, uint16_t(i.dst + 1), v1, false);
        } else if (op == I_ds_read_b64) {
            IrInst r;
            r.op = Op::LdsRead;
            r.ty = Ty::Tuple;
            r.sub = 8;
            r.nresults = 2;
            r.args[0] = addr;
            r.args[1] = eb;
            r.imm = i.ds_offset16();
            ValueId tid = emit(b, std::move(r), i.off);
            vout(b, i, i.dst, un(b, Op::Extract, Ty::U32, tid, i.off, 0), false);
            vout(b, i, uint16_t(i.dst + 1), un(b, Op::Extract, Ty::U32, tid, i.off, 1), false);
        } else {
            const bool is16 = (op == I_ds_read_u16 || op == I_ds_read_u16_d16_hi);
            const bool hi = (op == I_ds_read_u16_d16_hi);
            IrInst r;
            r.op = Op::LdsRead;
            r.ty = Ty::U32;
            r.sub = is16 ? 2 : 4;
            r.args[0] = addr;
            r.args[1] = eb;
            r.args[2] = hi ? read_u32(b, i.dst) : 0;
            r.imm = uint64_t(i.ds_offset16()) | (hi ? (1ull << 32) : 0ull);
            vout(b, i, emit(b, std::move(r), i.off), false);
        }
        return true;
    }
    case I_ds_write_b32:
    case I_ds_write_b64:
    case I_ds_write2_b32:
    case I_ds_write2st64_b32:
    case I_ds_write2_b64:
    case I_ds_write_b16:
    case I_ds_write_b16_d16_hi: {
        if (i.ds_gds())
            return fail(Reason::unsupported_form, &i, "GDS");
        m.uses_lds = true;
        ValueId addr = read_u32(b, i.src[0]);
        ValueId eb = exec_lane_bit(b, i.off);
        if (op == I_ds_write2_b32 || op == I_ds_write2st64_b32 || op == I_ds_write2_b64) {
            const bool b64 = (op == I_ds_write2_b64);
            const uint32_t st = (op == I_ds_write2st64_b32) ? 256u : b64 ? 8u : 4u;
            IrInst w0;
            w0.op = Op::LdsWrite;
            w0.ty = Ty::Void;
            w0.sub = b64 ? 8 : 4;
            w0.args[0] = addr;
            w0.args[1] = read_u32(b, i.src[1]);
            w0.args[2] = b64 ? read_u32(b, i.src[1] + 1) : 0;
            w0.args[3] = eb;
            w0.imm = uint32_t(i.ds_offset0()) * st;
            IrInst w1;
            w1.op = Op::LdsWrite;
            w1.ty = Ty::Void;
            w1.sub = b64 ? 8 : 4;
            w1.args[0] = addr;
            w1.args[1] = read_u32(b, i.src[2]);
            w1.args[2] = b64 ? read_u32(b, i.src[2] + 1) : 0;
            w1.args[3] = eb;
            w1.imm = uint32_t(i.ds_offset1()) * st;
            emit(b, std::move(w0), i.off);
            emit(b, std::move(w1), i.off);
        } else {
            const bool b64 = (op == I_ds_write_b64);
            const bool is16 = (op == I_ds_write_b16 || op == I_ds_write_b16_d16_hi);
            const bool hi = (op == I_ds_write_b16_d16_hi);
            IrInst w;
            w.op = Op::LdsWrite;
            w.ty = Ty::Void;
            w.sub = b64 ? 8 : is16 ? 2 : 4;
            w.args[0] = addr;
            w.args[1] = read_u32(b, i.src[1]);
            w.args[2] = b64 ? read_u32(b, i.src[1] + 1) : 0;
            w.args[3] = eb;
            w.imm = uint64_t(i.ds_offset16()) | (hi ? (1ull << 32) : 0ull);
            emit(b, std::move(w), i.off);
        }
        return true;
    }
    case I_ds_add_u32:
    case I_ds_and_b32:
    case I_ds_or_b32:
    case I_ds_max_i32:
    case I_ds_max_u32:
    case I_ds_min_u32:
    case I_ds_add_rtn_u32:
    case I_ds_wrxchg_rtn_b32:
    case I_ds_cmpst_rtn_b32: {
        if (i.ds_gds())
            return fail(Reason::unsupported_form, &i, "GDS");
        m.uses_lds = true;
        const bool rtn = (op == I_ds_add_rtn_u32 || op == I_ds_wrxchg_rtn_b32 || op == I_ds_cmpst_rtn_b32);
        const bool is_cmp = (op == I_ds_cmpst_rtn_b32);
        AtomicOp aop = (op == I_ds_add_u32 || op == I_ds_add_rtn_u32) ? AtomicOp::Add
                       : op == I_ds_and_b32                           ? AtomicOp::And
                       : op == I_ds_or_b32                            ? AtomicOp::Or
                       : op == I_ds_max_i32                           ? AtomicOp::SMax
                       : op == I_ds_max_u32                           ? AtomicOp::UMax
                       : op == I_ds_min_u32                           ? AtomicOp::UMin
                       : op == I_ds_wrxchg_rtn_b32                    ? AtomicOp::Swap
                                                                      : AtomicOp::CmpSwap;
        IrInst at;
        at.op = Op::LdsAtomic;
        at.ty = rtn ? Ty::U32 : Ty::Void;
        at.sub = uint8_t(aop);
        at.args[0] = read_u32(b, i.src[0]);
        at.args[1] = read_u32(b, i.src[1]);
        at.args[2] = is_cmp ? read_u32(b, i.src[2]) : 0;
        at.args[3] = exec_lane_bit(b, i.off);
        at.imm = uint64_t(i.ds_offset16()) | (rtn ? (1ull << 32) : 0ull) | (4ull << 40);
        ValueId r = emit(b, std::move(at), i.off);
        if (rtn)
            vout(b, i, r, false);
        return true;
    }

    default:
        return -1;
    }
}

// U8 Image Sample, U9 Image Load/Store/Resinfo/Atomic, BVH: 1 lifted, 0 refused, -1 not this family's.
int Lifter::lift_image(BlockId b, const Inst& i) {
    const uint16_t op = i.op;
    const Cfg::Block& B = g.blocks[b];
    (void)B;
    switch (op) {
    case I_image_sample:
    case I_image_sample_b:
    case I_image_sample_o:
    case I_image_sample_l:
    case I_image_sample_lz:
    case I_image_sample_c_lz:
    case I_image_sample_d:
    case I_image_sample_d_cl:
    case I_image_gather4_lz:
    case I_image_gather4_lz_o:
    case I_image_gather4_l:
    case I_image_gather4_l_o:
    case I_image_get_lod:
    case I_image_load:
    case I_image_load_mip:
    case I_image_store:
    case I_image_get_resinfo:
    case I_image_atomic_add:
    case I_image_atomic_or:
    case I_image_atomic_umin:
    case I_image_atomic_umax:
    case I_image_atomic_cmpswap:
    case I_image_bvh_intersect_ray:
    case I_image_bvh64_intersect_ray: {
        if (i.mimg_tfe() || i.mimg_lwe())
            return fail(Reason::unsupported_form, &i, "image tfe or lwe modifier");
        const bool is_bvh = (op == I_image_bvh_intersect_ray || op == I_image_bvh64_intersect_ray);
        const bool is_store = (op == I_image_store);
        const bool is_resinfo = (op == I_image_get_resinfo);
        const bool is_load = (op == I_image_load || op == I_image_load_mip);
        const bool is_atomic = (op == I_image_atomic_add || op == I_image_atomic_or || op == I_image_atomic_umin ||
                                op == I_image_atomic_umax || op == I_image_atomic_cmpswap);
        const bool is_sample = (!is_bvh && !is_store && !is_resinfo && !is_load && !is_atomic);
        if (is_bvh)
            m.uses_psb = true;
        else
            m.uses_images = true;
        if (is_sample)
            m.uses_samplers = true;

        const uint32_t dim = i.mimg_dim();
        const uint32_t dmask = i.mimg_dmask();
        const bool d16 = i.mimg_d16() != 0;
        const bool glc = i.mimg_glc() != 0;
        const int na = mimg_addr_dwords(i);
        const int nr = (is_bvh || i.mimg_r128()) ? 4 : 8;
        const bool is_gather = (op == I_image_gather4_lz || op == I_image_gather4_lz_o || op == I_image_gather4_l ||
                                op == I_image_gather4_l_o);
        const int ncomp = is_bvh ? 4 : is_gather ? 4 : __builtin_popcount(dmask);
        const int nregs = is_bvh ? 4 : std::max(1, d16 ? (ncomp + 1) / 2 : ncomp);
        const bool ret_val = is_bvh || is_sample || is_load || is_resinfo || (is_atomic && glc);
        const int ndata = is_store ? nregs : is_atomic ? ((op == I_image_atomic_cmpswap || dmask == 0x3) ? 2 : 1) : 0;
        if (is_atomic && op == I_image_atomic_umax && dmask == 0x3)
            m.uses_image_int64_atomics = true;

        IrInst im;
        if (is_bvh) {
            im.op = Op::BvhIntersect;
            im.sub = (op == I_image_bvh64_intersect_ray) ? 1 : 0;
        } else if (is_store) {
            im.op = Op::ImgStore;
        } else if (is_resinfo) {
            im.op = Op::ImgGetResinfo;
            im.args[1] = read_u32(b, i.src[0]);
        } else if (is_load) {
            im.op = Op::ImgLoad;
            im.sub = (op == I_image_load_mip) ? 1 : 0;
        } else if (is_atomic) {
            im.op = Op::ImgAtomic;
            im.sub = uint8_t(op == I_image_atomic_add    ? AtomicOp::Add
                             : op == I_image_atomic_or   ? AtomicOp::Or
                             : op == I_image_atomic_umin ? AtomicOp::UMin
                             : op == I_image_atomic_umax ? AtomicOp::UMax
                                                         : AtomicOp::CmpSwap);
        } else {
            im.op = Op::ImgSample;
            im.sub = uint8_t(op == I_image_sample         ? ImgSampleKind::Sample
                             : op == I_image_sample_b     ? ImgSampleKind::SampleB
                             : op == I_image_sample_o     ? ImgSampleKind::SampleO
                             : op == I_image_sample_l     ? ImgSampleKind::SampleL
                             : op == I_image_sample_lz    ? ImgSampleKind::SampleLZ
                             : op == I_image_sample_c_lz  ? ImgSampleKind::SampleCLZ
                             : op == I_image_sample_d     ? ImgSampleKind::SampleD
                             : op == I_image_sample_d_cl  ? ImgSampleKind::SampleDCL
                             : op == I_image_gather4_lz   ? ImgSampleKind::Gather4LZ
                             : op == I_image_gather4_lz_o ? ImgSampleKind::Gather4LZO
                             : op == I_image_gather4_l    ? ImgSampleKind::Gather4L
                             : op == I_image_gather4_l_o  ? ImgSampleKind::Gather4LO
                                                          : ImgSampleKind::GetLod);
        }
        im.ty = ret_val ? Ty::Tuple : Ty::Void;
        im.nresults =
            uint8_t(ret_val ? (is_atomic ? ((dmask == 0x3 && op != I_image_atomic_cmpswap) ? 2 : 1) : nregs) : 0);
        im.flags =
            uint16_t((glc ? IF_Glc : 0) | (i.mimg_dlc() ? IF_Dlc : 0) | (d16 ? IF_D16 : 0) |
                     (i.mimg_a16() ? IF_A16 : 0) | (i.mimg_r128() ? IF_R128 : 0) | (i.mimg_unorm() ? IF_Unorm : 0));
        im.imm = pack_img_meta(dim, dmask, uint32_t(na), uint32_t(nr), uint32_t(ndata));
        im.args[0] = exec_lane_bit(b, i.off);
        if (!is_resinfo) {
            for (int k = 0; k < na; k++) {
                const uint16_t ar = i.mimg_nsa() ? i.mimg_addr(k) : uint16_t(i.src[0] + k);
                im.extra.push_back(read_u32(b, ar));
            }
        }
        for (int k = 0; k < nr; k++)
            im.extra.push_back(src32(b, i, uint16_t(i.src[1] + k)));
        if (is_sample)
            for (int k = 0; k < 4; k++)
                im.extra.push_back(src32(b, i, uint16_t(i.src[2] + k)));
        if (is_store || is_atomic) {
            for (int k = 0; k < ndata; k++)
                im.extra.push_back(read_u32(b, i.dst + k));
        } else if (is_resinfo) {
            for (int k = 0; k < nregs; k++)
                im.extra.push_back(read_u32(b, i.dst + k));
        } else if (d16 && (ncomp & 1)) {
            // Odd d16 channel count preserves high half of last destination VGPR!
            im.extra.push_back(read_u32(b, i.dst + nregs - 1));
        }
        const int nout = im.nresults;
        ValueId tid = emit(b, std::move(im), i.off);
        if (ret_val) {
            for (int k = 0; k < nout; k++)
                vout(b, i, uint16_t(i.dst + k), un(b, Op::Extract, Ty::U32, tid, i.off, uint8_t(k)), false);
        }
        return true;
    }

    default:
        return -1;
    }
}

// Interp & Export: 1 lifted, 0 refused, -1 not this family's.
int Lifter::lift_interp_export(BlockId b, const Inst& i) {
    const uint16_t op = i.op;
    const Cfg::Block& B = g.blocks[b];
    (void)B;
    switch (op) {
    case I_v_interp_p1_f32: {
        const uint64_t imm = uint64_t(i.interp_attr()) | (uint64_t(i.interp_chan()) << 8);
        vout(b, i,
             to_u32(b, un(b, Op::InterpP1, Ty::F32, to_f32(b, read_u32(b, i.src[0]), i.off), i.off, 0, imm), i.off),
             true);
        return true;
    }
    case I_v_interp_p2_f32: {
        const uint64_t imm = uint64_t(i.interp_attr()) | (uint64_t(i.interp_chan()) << 8);
        vout(b, i,
             to_u32(b,
                    bin(b, Op::InterpP2, Ty::F32, to_f32(b, read_u32(b, i.dst), i.off),
                        to_f32(b, read_u32(b, i.src[0]), i.off), i.off, 0, imm),
                    i.off),
             true);
        return true;
    }
    case I_v_interp_mov_f32: {
        const uint64_t imm =
            uint64_t(i.interp_attr()) | (uint64_t(i.interp_chan()) << 8) | (uint64_t(i.src[0] & 3u) << 16);
        IrInst ins;
        ins.op = Op::InterpMov;
        ins.ty = Ty::F32;
        ins.imm = imm;
        vout(b, i, to_u32(b, emit(b, std::move(ins), i.off), i.off), true);
        return true;
    }
    case I_v_interp_p1ll_f16: {
        if (i.abs() || i.neg() || i.clamp() || i.omod() || i.opsel())
            return fail(Reason::unsupported_form, &i, "a modifier on a 16-bit interpolation");
        const uint32_t attr = i.src[0] & 0x3fu;
        const uint32_t chan = (i.src[0] >> 6) & 3u;
        const uint32_t high = (i.src[0] >> 8) & 1u;
        const uint64_t imm = uint64_t(attr) | (uint64_t(chan) << 8) | (uint64_t(high) << 16);
        ValueId I = to_f32(b, read_u32(b, i.src[1]), i.off);
        vout(b, i, to_u32(b, un(b, Op::InterpP1llF16, Ty::F32, I, i.off, 0, imm), i.off), false);
        return true;
    }
    case I_v_interp_p2_f16: {
        if (i.abs() || i.neg() || i.clamp() || i.omod() || i.opsel())
            return fail(Reason::unsupported_form, &i, "a modifier on a 16-bit interpolation");
        const uint32_t attr = i.src[0] & 0x3fu;
        const uint32_t chan = (i.src[0] >> 6) & 3u;
        const uint32_t high = (i.src[0] >> 8) & 1u;
        const uint64_t imm = uint64_t(attr) | (uint64_t(chan) << 8) | (uint64_t(high) << 16);
        ValueId p1 = to_f32(b, read_u32(b, i.src[2]), i.off);
        ValueId J = to_f32(b, read_u32(b, i.src[1]), i.off);
        ValueId r = tri(b, Op::InterpP2F16, Ty::U32, p1, J, read_u32(b, i.dst), i.off, 0, imm);
        vout(b, i, r, false);
        return true;
    }
    case I_exp: {
        IrInst ex;
        ex.op = Op::Export;
        ex.ty = Ty::Void;
        ex.imm = uint64_t(i.exp_tgt()) | (uint64_t(i.exp_en()) << 8) | (uint64_t(i.exp_compr()) << 12) |
                 (uint64_t(i.exp_done()) << 13) | (uint64_t(i.exp_vm()) << 14);
        if (i.exp_compr()) {
            ex.args[0] = (i.exp_en() & 3u) ? read_u32(b, i.exp_src(0)) : m.c32(0);
            ex.args[1] = m.c32(0);
            ex.args[2] = (i.exp_en() & 12u) ? read_u32(b, i.exp_src(1)) : m.c32(0);
            ex.args[3] = m.c32(0);
        } else {
            for (int k = 0; k < 4; k++)
                ex.args[k] = (i.exp_en() >> k & 1u) ? read_u32(b, i.exp_src(k)) : m.c32(0);
        }
        ex.extra.push_back(exec_lane_bit(b, i.off));
        emit(b, std::move(ex), i.off);
        return true;
    }
    default:
        return -1;
    }
}

} // namespace xlat::ir::lift
