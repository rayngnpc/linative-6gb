// Human-readable printer and enum name tables for xlat::ir.
#include "ir.h"

#include <cstdio>
#include <sstream>

namespace xlat::ir {

const char* ty_name(Ty ty) {
    switch (ty) {
    case Ty::Void:
        return "void";
    case Ty::B1:
        return "b1";
    case Ty::U32:
        return "u32";
    case Ty::F32:
        return "f32";
    case Ty::U64:
        return "u64";
    case Ty::F64:
        return "f64";
    case Ty::F16:
        return "f16";
    case Ty::Mask:
        return "mask";
    case Ty::Tuple:
        return "tuple";
    case Ty::U32x4:
        return "u32x4";
    }
    return "?";
}

const char* scope_name(Scope sc) {
    switch (sc) {
    case Scope::Thread:
        return "T";
    case Scope::Quad:
        return "Q";
    case Scope::Subgroup:
        return "SG";
    case Scope::ConsoleWave:
        return "W";
    case Scope::Workgroup:
        return "WG";
    case Scope::Global:
        return "G";
    }
    return "?";
}

const char* wave_mode_name(WaveMode wm) {
    switch (wm) {
    case WaveMode::Independent:
        return "independent";
    case WaveMode::SubgroupConvergent:
        return "subgroup-convergent";
    case WaveMode::WorkgroupLockstep:
        return "workgroup-lockstep";
    }
    return "?";
}

const char* op_name(Op op) {
    switch (op) {
    case Op::Invalid:
        return "invalid";
    case Op::Nop:
        return "nop";
    case Op::Const32:
        return "const32";
    case Op::Const64:
        return "const64";
    case Op::ConstBool:
        return "const_b1";
    case Op::Undef:
        return "undef";
    case Op::Entry:
        return "entry";
    case Op::Phi:
        return "phi";
    case Op::Copy:
        return "copy";
    case Op::Bitcast:
        return "bitcast";
    case Op::Extract:
        return "extract";
    case Op::Addr48SignExt:
        return "addr48_sext";
    case Op::Pack64:
        return "pack64";
    case Op::Lo32:
        return "lo32";
    case Op::Hi32:
        return "hi32";
    case Op::GetPc64:
        return "getpc64";
    case Op::Branch:
        return "br";
    case Op::CondBranch:
        return "cbr";
    case Op::Return:
        return "ret";
    case Op::Barrier:
        return "barrier";
    case Op::SendMsg:
        return "sendmsg";
    case Op::VertexFetch:
        return "vertex_fetch";
    case Op::SetRegMode:
        return "setreg_mode";
    case Op::Param:
        return "param";
    case Op::Call:
        return "call";
    case Op::MaskConst:
        return "mask_const";
    case Op::MaskEntry:
        return "mask_entry";
    case Op::MaskFromLane:
        return "mask_from_lane";
    case Op::MaskFromBits:
        return "mask_from_bits";
    case Op::MaskBfm:
        return "mask_bfm";
    case Op::MaskAnd:
        return "mask_and";
    case Op::MaskOr:
        return "mask_or";
    case Op::MaskXor:
        return "mask_xor";
    case Op::MaskAndN2:
        return "mask_andn2";
    case Op::MaskNot:
        return "mask_not";
    case Op::MaskSelect:
        return "mask_select";
    case Op::MaskWqm:
        return "mask_wqm";
    case Op::MaskLaneBit:
        return "mask_lane_bit";
    case Op::MaskAny:
        return "mask_any";
    case Op::MaskEq:
        return "mask_eq";
    case Op::MaskNe:
        return "mask_ne";
    case Op::MaskPopCount:
        return "mask_popcnt";
    case Op::MaskFirstOne:
        return "mask_ff1";
    case Op::MaskLo:
        return "mask_lo";
    case Op::MaskHi:
        return "mask_hi";
    case Op::LaneSelect:
        return "lane_select";
    case Op::ReadFirstLane:
        return "readfirstlane";
    case Op::ReadLane:
        return "readlane";
    case Op::WriteLane:
        return "writelane";
    case Op::Dpp16:
        return "dpp16";
    case Op::Dpp8:
        return "dpp8";
    case Op::PermLaneX16:
        return "permlanex16";
    case Op::DsSwizzle:
        return "ds_swizzle";
    case Op::DsBpermute:
        return "ds_bpermute";
    case Op::MbcntLo:
        return "mbcnt_lo";
    case Op::MbcntHi:
        return "mbcnt_hi";
    case Op::WorkgroupAny:
        return "wg_any";
    case Op::LNot:
        return "lnot";
    case Op::LAnd:
        return "land";
    case Op::LOr:
        return "lor";
    case Op::LXor:
        return "lxor";
    case Op::Select:
        return "select";
    case Op::IAdd:
        return "iadd";
    case Op::ISub:
        return "isub";
    case Op::IAddCarry:
        return "iadd_carry";
    case Op::ISubBorrow:
        return "isub_borrow";
    case Op::IAddCoCi:
        return "iadd_coci";
    case Op::ISubCoCi:
        return "isub_coci";
    case Op::IMul:
        return "imul";
    case Op::UMulHi:
        return "umul_hi";
    case Op::SMulHi:
        return "smul_hi";
    case Op::IMul24U:
        return "imul24_u";
    case Op::IMul24S:
        return "imul24_s";
    case Op::IMad24U:
        return "imad24_u";
    case Op::IMad24S:
        return "imad24_s";
    case Op::IMad64U32:
        return "imad64_u32";
    case Op::IAnd:
        return "iand";
    case Op::IOr:
        return "ior";
    case Op::IXor:
        return "ixor";
    case Op::IXnor:
        return "ixnor";
    case Op::INot:
        return "inot";
    case Op::IAndN2:
        return "iandn2";
    case Op::IOrN2:
        return "iorn2";
    case Op::IShl:
        return "ishl";
    case Op::ILShr:
        return "ilshr";
    case Op::IAShr:
        return "iashr";
    case Op::IShl64:
        return "ishl64";
    case Op::ILShr64:
        return "ilshr64";
    case Op::IBitset0:
        return "ibitset0";
    case Op::IBitset1:
        return "ibitset1";
    case Op::IBfm:
        return "ibfm";
    case Op::IBfeU:
        return "ibfe_u";
    case Op::IBfeS:
        return "ibfe_s";
    case Op::IBfi:
        return "ibfi";
    case Op::IBfRev:
        return "ibfrev";
    case Op::IBcnt:
        return "ibcnt";
    case Op::IFF1:
        return "iff1";
    case Op::IFlbitU:
        return "iflbit_u";
    case Op::IFlbitS:
        return "iflbit_s";
    case Op::IAlignBit:
        return "ialignbit";
    case Op::IAlignByte:
        return "ialignbyte";
    case Op::IPerm:
        return "iperm";
    case Op::IMinU:
        return "imin_u";
    case Op::IMaxU:
        return "imax_u";
    case Op::IMinS:
        return "imin_s";
    case Op::IMaxS:
        return "imax_s";
    case Op::IMin3U:
        return "imin3_u";
    case Op::IMax3U:
        return "imax3_u";
    case Op::IMed3U:
        return "imed3_u";
    case Op::IMed3S:
        return "imed3_s";
    case Op::IAbsS:
        return "iabs_s";
    case Op::IAdd3:
        return "iadd3";
    case Op::ILshlAdd:
        return "ilshl_add";
    case Op::IAddLshl:
        return "iadd_lshl";
    case Op::ILshlOr:
        return "ilshl_or";
    case Op::IAndOr:
        return "iand_or";
    case Op::IOr3:
        return "ior3";
    case Op::IXad:
        return "ixad";
    case Op::IAddU16:
        return "iadd_u16";
    case Op::ILShr16:
        return "ilshr_16";
    case Op::PkLShl16:
        return "pk_lshl_16";
    case Op::PkLShr16:
        return "pk_lshr_16";
    case Op::ICmp:
        return "icmp";
    case Op::ICmp64:
        return "icmp64";
    case Op::ICmp16:
        return "icmp16";
    case Op::FAdd:
        return "fadd";
    case Op::FSub:
        return "fsub";
    case Op::FMul:
        return "fmul";
    case Op::FMulLegacy:
        return "fmul_legacy";
    case Op::FFma:
        return "ffma";
    case Op::FMad:
        return "fmad";
    case Op::FMadLegacy:
        return "fmad_legacy";
    case Op::FMin:
        return "fmin";
    case Op::FMax:
        return "fmax";
    case Op::FMin3:
        return "fmin3";
    case Op::FMax3:
        return "fmax3";
    case Op::FMed3:
        return "fmed3";
    case Op::FClampOrd:
        return "fclamp_ord";
    case Op::FOutMod:
        return "foutmod";
    case Op::FClamp01:
        return "fclamp01";
    case Op::FAbs:
        return "fabs";
    case Op::FNeg:
        return "fneg";
    case Op::FCeil:
        return "fceil";
    case Op::FFloor:
        return "ffloor";
    case Op::FTrunc:
        return "ftrunc";
    case Op::FRndNE:
        return "frndne";
    case Op::FFract:
        return "ffract";
    case Op::FRcp:
        return "frcp";
    case Op::FRcpIflag:
        return "frcp_iflag";
    case Op::FRsq:
        return "frsq";
    case Op::FSqrt:
        return "fsqrt";
    case Op::FSin:
        return "fsin";
    case Op::FCos:
        return "fcos";
    case Op::FExp2:
        return "fexp2";
    case Op::FLog2:
        return "flog2";
    case Op::FCubeId:
        return "fcubeid";
    case Op::FCubeMa:
        return "fcubema";
    case Op::FCubeSc:
        return "fcubesc";
    case Op::FCubeTc:
        return "fcubetc";
    case Op::FAdd64:
        return "fadd64";
    case Op::FCmp:
        return "fcmp";
    case Op::FClass:
        return "fclass";
    case Op::FFmaMixF32:
        return "ffma_mix_f32";
    case Op::FFmaMixLoF16:
        return "ffma_mixlo_f16";
    case Op::FFmaMixHiF16:
        return "ffma_mixhi_f16";
    case Op::PackF16:
        return "pack_f16";
    case Op::F16Add:
        return "f16_add";
    case Op::F16Sub:
        return "f16_sub";
    case Op::F16Mul:
        return "f16_mul";
    case Op::F16Fma:
        return "f16_fma";
    case Op::F16Min:
        return "f16_min";
    case Op::F16Max:
        return "f16_max";
    case Op::F16Min3:
        return "f16_min3";
    case Op::F16Max3:
        return "f16_max3";
    case Op::F16Med3:
        return "f16_med3";
    case Op::F16Trunc:
        return "f16_trunc";
    case Op::F16Rcp:
        return "f16_rcp";
    case Op::F16Rsq:
        return "f16_rsq";
    case Op::F16Sqrt:
        return "f16_sqrt";
    case Op::F16Exp2:
        return "f16_exp2";
    case Op::F16Sin:
        return "f16_sin";
    case Op::F16Cos:
        return "f16_cos";
    case Op::F16Cmp:
        return "f16_cmp";
    case Op::PkF16Add:
        return "pk_f16_add";
    case Op::PkF16Mul:
        return "pk_f16_mul";
    case Op::PkF16Fma:
        return "pk_f16_fma";
    case Op::PkF16Min:
        return "pk_f16_min";
    case Op::PkF16Max:
        return "pk_f16_max";
    case Op::CvtF32I32:
        return "cvt_f32_i32";
    case Op::CvtF32U32:
        return "cvt_f32_u32";
    case Op::CvtU32F32:
        return "cvt_u32_f32";
    case Op::CvtI32F32:
        return "cvt_i32_f32";
    case Op::CvtF32F16:
        return "cvt_f32_f16";
    case Op::CvtF16F32:
        return "cvt_f16_f32";
    case Op::CvtF16F32NoNaN:
        return "cvt_f16_f32_nonan";
    case Op::CvtF32F64:
        return "cvt_f32_f64";
    case Op::CvtUByteF32:
        return "cvt_ubyte_f32";
    case Op::CvtPkRtzF16F32:
        return "cvt_pkrtz_f16_f32";
    case Op::CvtPkU8F32:
        return "cvt_pk_u8_f32";
    case Op::MovRelRead:
        return "movrel_read";
    case Op::MovRelWrite:
        return "movrel_write";
    case Op::SLoad:
        return "sload";
    case Op::SBufferLoad:
        return "sbuf_load";
    case Op::UboLoad:
        return "ubo_load";
    case Op::BufLoad:
        return "buf_load";
    case Op::BufStore:
        return "buf_store";
    case Op::BufLoadFmt:
        return "buf_load_fmt";
    case Op::BufStoreFmt:
        return "buf_store_fmt";
    case Op::GlobalLoad:
        return "global_load";
    case Op::GlobalStore:
        return "global_store";
    case Op::BufAtomic:
        return "buf_atomic";
    case Op::GlobalAtomic:
        return "global_atomic";
    case Op::LdsRead:
        return "lds_read";
    case Op::LdsWrite:
        return "lds_write";
    case Op::LdsAtomic:
        return "lds_atomic";
    case Op::ImgSample:
        return "img_sample";
    case Op::ImgLoad:
        return "img_load";
    case Op::ImgStore:
        return "img_store";
    case Op::ImgGetResinfo:
        return "img_resinfo";
    case Op::ImgAtomic:
        return "img_atomic";
    case Op::BvhIntersect:
        return "bvh_intersect";
    case Op::RayQuery:
        return "ray_query";
    case Op::RayQueryInit:
        return "ray_query_init";
    case Op::RayQueryProceed:
        return "ray_query_proceed";
    case Op::RayQueryConfirm:
        return "ray_query_confirm";
    case Op::RayQueryInfo:
        return "ray_query_info";
    case Op::InterpP1:
        return "interp_p1";
    case Op::InterpP2:
        return "interp_p2";
    case Op::InterpMov:
        return "interp_mov";
    case Op::InterpP1llF16:
        return "interp_p1ll_f16";
    case Op::InterpP2F16:
        return "interp_p2_f16";
    case Op::InterpAttr:
        return "interp_attr";
    case Op::Export:
        return "export";
    case Op::LowTuple:
        return "low_tuple";
    case Op::LowAssume:
        return "low_assume";
    case Op::LowLdsInside:
        return "low_lds_inside";
    case Op::LowLdsLoad:
        return "low_lds_load";
    case Op::LowLdsStore:
        return "low_lds_store";
    case Op::LowLdsAtomic:
        return "low_lds_atomic";
    case Op::LowAddr48:
        return "low_addr48";
    case Op::LowAddrAdd:
        return "low_addr_add";
    case Op::LowCodeLoad:
        return "low_code_load";
    case Op::LowMemLoad:
        return "low_mem_load";
    case Op::LowMemStore:
        return "low_mem_store";
    case Op::LowMemAtomic:
        return "low_mem_atomic";
    case Op::LowRootWord:
        return "low_root_word";
    case Op::LowDescExtent:
        return "low_desc_extent";
    case Op::LowDescDecode:
        return "low_desc_decode";
    case Op::LowDescFmt:
        return "low_desc_fmt";
    case Op::LowHeapBase:
        return "low_heap_base";
    case Op::LowGuardedLoad:
        return "low_guarded_load";
    case Op::LowBufAddr:
        return "low_buf_addr";
    case Op::LowBufLoad:
        return "low_buf_load";
    case Op::LowFmtField:
        return "low_fmt_field";
    case Op::LowBufLoadFmt:
        return "low_buf_load_fmt";
    case Op::LowBufStore:
        return "low_buf_store";
    case Op::LowBufAtomic:
        return "low_buf_atomic";
    case Op::LowLimitLoad:
        return "low_limit_load";
    case Op::LowBlockLoad:
        return "low_block_load";
    case Op::LowCbvLoad:
        return "low_cbv_load";
    case Op::LowSsboLoad:
        return "low_ssbo_load";
    case Op::LowSsboStore:
        return "low_ssbo_store";
    case Op::LowWitness:
        return "low_witness";
    case Op::LowIf:
        return "low_if";
    case Op::LowElse:
        return "low_else";
    case Op::LowEndIf:
        return "low_end_if";
    case Op::LowMerge:
        return "low_merge";
    case Op::LowWitUse:
        return "low_wit_use";
    case Op::LowSlotLoad:
        return "low_slot_load";
    case Op::LowSlotStore:
        return "low_slot_store";
    case Op::LowFmtLoadFn:
        return "low_fmt_load_fn";
    case Op::LowFmtStoreFn:
        return "low_fmt_store_fn";
    case Op::LowFmtLoadConst:
        return "low_fmt_load_const";
    case Op::LowFmtStoreConst:
        return "low_fmt_store_const";
    case Op::LowTexelLoad:
        return "low_texel_load";
    case Op::LowTexelStore:
        return "low_texel_store";
    case Op::LowImgClass:
        return "low_img_class";
    case Op::LowImgClassIs:
        return "low_img_class_is";
    case Op::LowImgCoord:
        return "low_img_coord";
    case Op::LowImgLoad:
        return "low_img_load";
    case Op::LowImgUnpack4:
        return "low_img_unpack4";
    case Op::LowImgStore:
        return "low_img_store";
    case Op::LowImgAtomic:
        return "low_img_atomic";
    case Op::LowImgResinfo:
        return "low_img_resinfo";
    case Op::LowImgSampler:
        return "low_img_sampler";
    case Op::LowImgSamplePrep:
        return "low_img_sample_prep";
    case Op::LowImgQuadAny:
        return "low_img_quad_any";
    case Op::LowImgQuadActive:
        return "low_img_quad_active";
    case Op::LowImgSample:
        return "low_img_sample";
    case Op::LowImgGather:
        return "low_img_gather";
    case Op::Count:
        return "count";
    }
    return "?";
}

std::string print_ir(const IrModule& m) {
    std::ostringstream ss;
    ss << "; stage=" << int(m.stage) << " wave=" << m.wave << " mode=" << wave_mode_name(m.wave_mode)
       << " group=" << m.group[0] << "x" << m.group[1] << "x" << m.group[2] << " lds=" << m.lds_bytes << "\n";
    auto fmt_inst = [&](ValueId id) {
        const IrInst& ins = m.insts[id];
        if (ins.flags & IF_Dead)
            return;
        ss << "  ";
        if (ins.ty != Ty::Void)
            ss << "%" << id << " : " << ty_name(ins.ty) << "[" << scope_name(ins.scope) << "] = ";
        ss << op_name(ins.op);
        if (ins.sub)
            ss << "." << int(ins.sub);
        bool first = true;
        auto sep = [&]() {
            ss << (first ? " " : ", ");
            first = false;
        };
        for (int k = 0; k < 4; k++)
            if (ins.args[k]) {
                sep();
                ss << "%" << ins.args[k];
            }
        if (ins.op == Op::Phi) {
            for (size_t k = 0; k < ins.extra.size(); k += 2) {
                sep();
                ss << "[%" << ins.extra[k] << ", bb" << ins.extra[k + 1] << "]";
            }
        } else {
            for (ValueId v : ins.extra) {
                sep();
                ss << "%" << v;
            }
        }
        if (ins.imm) {
            sep();
            char buf[32];
            snprintf(buf, sizeof(buf), "imm=0x%llx", static_cast<unsigned long long>(ins.imm));
            ss << buf;
        }
        ss << "\n";
    };
    ss << "entry_values:\n";
    for (ValueId id : m.entry_values)
        fmt_inst(id);
    for (BlockId b : m.rpo) {
        const IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        ss << "bb" << b << (B.group_uniform ? " [GU]" : "") << ": ; preds=[";
        for (size_t k = 0; k < B.preds.size(); k++)
            ss << (k ? "," : "") << B.preds[k];
        ss << "] succs=[";
        for (size_t k = 0; k < B.succs.size(); k++)
            ss << (k ? "," : "") << B.succs[k];
        ss << "]\n";
        for (ValueId id : B.phis)
            fmt_inst(id);
        for (ValueId id : B.body)
            fmt_inst(id);
        if (B.term)
            fmt_inst(B.term);
    }
    return ss.str();
}

} // namespace xlat::ir
