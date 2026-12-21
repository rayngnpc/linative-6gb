// SpvEmitCtx helper methods: lazy types/capabilities, constants, SSA/spill value lookup, exec guards,
// lane/base/LDS/push/shell helpers, and float/f16/fma routines.
#include "spv_emit_internal.h"

#include <algorithm>

namespace xlat::ir {

namespace {

enum : uint16_t {
    OpFConvert = 115,
    OpFOrdLessThan = 184,
    OpFOrdGreaterThan = 186,
};

enum : uint32_t {
    G_UMin = 38,
    G_Fma = 50,
    G_UnpackHalf2x16 = 62,
    CapFloat16 = 9,
    CapFloat64 = 10,
    CapInt16 = 22,
};

} // namespace

bool SpvEmitCtx::fail(Reason r, const IrInst& ins, const std::string& detail) {
    if (!failed) {
        failed = true;
        ref.reason = r;
        ref.offset = ins.orig_pc;
        ref.text = op_name(ins.op);
        ref.detail = detail;
    }
    return false;
}

bool SpvEmitCtx::unimplemented(const IrInst& ins) {
    return fail(Reason::unsupported_operation, ins,
                std::string("IR SPIR-V emitter: unimplemented op ") + op_name(ins.op));
}

uint32_t SpvEmitCtx::spv_type(Ty ty) {
    switch (ty) {
    case Ty::Void:
        return t_void;
    case Ty::U32:
        return t_u32;
    case Ty::F32:
        return t_f32;
    case Ty::U64:
        return t_u64;
    case Ty::F64:
        return t_f64_type();
    case Ty::F16:
        return t_f16_type();
    case Ty::B1:
        return t_bool;
    case Ty::Mask:
        return t_mask();
    case Ty::Tuple:
        return t_void;
    case Ty::U32x4:
        return m.t_vec(t_u32, 4);
    }
    return t_u32;
}

uint32_t SpvEmitCtx::t_f64_type() {
    if (!t_f64_) {
        m.capability(CapFloat64);
        require_feature(feat_float64);
        t_f64_ = m.intern(spv::OpTypeFloat, {64});
    }
    return t_f64_;
}

uint32_t SpvEmitCtx::t_f16_type() {
    if (!t_f16_) {
        m.capability(CapFloat16);
        require_feature(feat_float16);
        t_f16_ = m.intern(spv::OpTypeFloat, {16});
    }
    return t_f16_;
}

uint32_t SpvEmitCtx::t_u8_type() {
    if (!t_u8_) {
        m.capability(spv::CapInt8);
        require_feature(feat_int8);
        t_u8_ = m.intern(spv::OpTypeInt, {8, 0});
    }
    return t_u8_;
}

uint32_t SpvEmitCtx::t_u16_type() {
    if (!t_u16_) {
        m.capability(CapInt16);
        require_feature(feat_int16);
        t_u16_ = m.intern(spv::OpTypeInt, {16, 0});
    }
    return t_u16_;
}

uint32_t SpvEmitCtx::t_i16_type() {
    if (!t_i16_) {
        m.capability(CapInt16);
        require_feature(feat_int16);
        t_i16_ = m.intern(spv::OpTypeInt, {16, 1});
    }
    return t_i16_;
}

uint32_t SpvEmitCtx::t_pu8_psb() {
    if (!t_pu8_psb_) {
        t_pu32_psb();
        m.capability(spv::CapStorageBuffer8BitAccess);
        require_feature(feat_storage_buffer_8bit);
        t_pu8_psb_ = m.t_ptr(spv::PhysicalStorageBuffer, t_u8_type());
    }
    return t_pu8_psb_;
}

uint32_t SpvEmitCtx::t_pu16_psb() {
    if (!t_pu16_psb_) {
        t_pu32_psb();
        m.capability(spv::CapStorageBuffer16BitAccess);
        require_feature(feat_storage_buffer_16bit);
        t_pu16_psb_ = m.t_ptr(spv::PhysicalStorageBuffer, t_u16_type());
    }
    return t_pu16_psb_;
}

uint32_t SpvEmitCtx::t_pu32_psb() {
    if (!t_pu32_psb_) {
        uses_psb_ = true;
        m.capability(spv::CapPhysicalStorageBufferAddresses);
        require_feature(feat_buffer_device_address);
        t_pu32_psb_ = m.t_ptr(spv::PhysicalStorageBuffer, t_u32);
    }
    return t_pu32_psb_;
}

uint32_t SpvEmitCtx::glsl_id() {
    if (!glsl_) {
        glsl_ = m.id();
        std::vector<uint32_t> ops = {glsl_};
        spv::Module::put_string(ops, "GLSL.std.450");
        spv::Module::put(m.imports, spv::OpExtInstImport, ops.data(), ops.size());
    }
    return glsl_;
}

uint32_t SpvEmitCtx::glsl(uint32_t ext_op, uint32_t ty, std::initializer_list<uint32_t> args) {
    std::vector<uint32_t> ops;
    ops.reserve(2 + args.size());
    ops.push_back(glsl_id());
    ops.push_back(ext_op);
    ops.insert(ops.end(), args.begin(), args.end());
    return m.op(spv::OpExtInst, ty, ops.data(), ops.size());
}

uint32_t SpvEmitCtx::add_private_var(uint32_t ty) {
    const uint32_t v = m.variable(m.t_ptr(spv::Private, ty), spv::Private);
    interface.push_back(v);
    return v;
}

uint32_t SpvEmitCtx::add_workgroup_var(uint32_t ty) {
    const uint32_t v = m.variable(m.t_ptr(spv::Workgroup, ty), spv::Workgroup);
    interface.push_back(v);
    return v;
}

uint32_t SpvEmitCtx::add_func_var(uint32_t ty) {
    const uint32_t id = m.id();
    const uint32_t pty = m.t_ptr(spv::Function, ty);
    spv::Module::put(func_var_decls, spv::OpVariable, {pty, id, spv::Function});
    return id;
}

uint32_t SpvEmitCtx::build_helper(uint32_t ret_ty, std::initializer_list<uint32_t> param_tys,
                                  const std::function<uint32_t(const uint32_t*)>& build, uint32_t func_ctrl) {
    const uint32_t fn_ty = m.t_fn(ret_ty, param_tys.begin(), param_tys.size());
    const uint32_t fn = m.id();
    std::vector<uint32_t> saved;
    saved.swap(m.code);
    m.op0(spv::OpFunction, {ret_ty, fn, func_ctrl, fn_ty});
    std::vector<uint32_t> params;
    params.reserve(param_tys.size());
    for (uint32_t pt : param_tys) {
        const uint32_t p = m.id();
        m.op0(spv::OpFunctionParameter, {pt, p});
        params.push_back(p);
    }
    m.label(m.id());
    if (t_spill)
        t_spill->helper_depth++;
    const uint32_t rv = build(params.data());
    if (t_spill)
        t_spill->helper_depth--;
    if (ret_ty == t_void)
        m.op0(spv::OpReturn, {});
    else
        m.op0(spv::OpReturnValue, {rv});
    m.op0(spv::OpFunctionEnd, {});
    helpers.insert(helpers.end(), m.code.begin(), m.code.end());
    saved.swap(m.code);
    return fn;
}

uint32_t SpvEmitCtx::val(ValueId v) {
    if (!v || v >= ir.insts.size())
        return c32(0);
    const IrInst& ins = ir.insts[v];
    // Constants and Undef are module-scoped and require no spill variables.
    if (ins.op == Op::Const32) {
        if (ins.ty == Ty::F32) {
            // A signalling NaN is never a float OpConstant: NVIDIA quiets it (0x7f800001 -> 0x7fc00001; ir.h)
            if (is_snan32(uint32_t(ins.imm)))
                return bitcast(t_f32, c32(uint32_t(ins.imm)));
            return cf32(uint32_t(ins.imm));
        }
        return c32(uint32_t(ins.imm));
    }
    if (ins.op == Op::Const64) {
        if (ins.ty == Ty::F64) {
            const uint32_t ty = t_f64_type();
            const uint32_t lo = uint32_t(ins.imm & 0xffffffffull);
            const uint32_t hi = uint32_t(ins.imm >> 32);
            const uint64_t b = ins.imm; // a signalling NaN goes out as integer bits, as for F32
            if ((b & 0x7ff0000000000000ull) == 0x7ff0000000000000ull && (b & 0x000fffffffffffffull) &&
                !(b & 0x0008000000000000ull))
                return bitcast(ty, c64(b));
            return m.intern(spv::OpConstant, {ty, lo, hi});
        }
        return c64(ins.imm);
    }
    if (ins.op == Op::ConstBool)
        return cbool(ins.imm != 0);
    if (ins.op == Op::MaskConst) {
        if (wave_mode == WaveMode::Independent)
            return cbool(ins.imm != 0);
        if (ir.wave == 64)
            return c64(ins.imm ? ~0ull : 0ull);
        return c32(ins.imm ? ~0u : 0u);
    }
    if (ins.op == Op::Undef) {
        // B4: Undef is ONE fixed per-lane value observed identically by every use; writers emit constant 0.
        switch (ins.ty) {
        case Ty::B1:
            return cbool(false);
        case Ty::U32:
            return c32(0);
        case Ty::F32:
            return cf32(0);
        case Ty::U64:
            return c64(0);
        case Ty::F64:
            return m.intern(spv::OpConstant, {t_f64_type(), 0u, 0u}, true);
        case Ty::Mask:
            return wave_mode == WaveMode::Independent ? cbool(false) : (ir.wave == 64 ? c64(0) : c32(0));
        case Ty::U32x4: {
            const uint32_t z = c32(0);
            return m.intern(spv::OpConstantComposite, {m.t_vec(t_u32, 4), z, z, z, z}, true);
        }
        default:
            return c32(0);
        }
    }

    // Hoisted entry values stay valid across the entire function.
    if (is_hoisted_op(ins.op) && block_val[v])
        return block_val[v];

    // Block-local or cached in current SPIR-V block.
    if (block_val[v] && (!spill_var[v] || gen_live(block_val_gen[v])))
        return block_val[v];

    // Spilled cross-block value or Phi: load from Function variable and cache for this SPIR-V block.
    if (spill_var[v]) {
        const uint32_t ld = m.op(spv::OpLoad, spv_type_of(v), {spill_var[v]});
        block_val[v] = ld;
        block_val_gen[v] = cur_gen;
        return ld;
    }
    return block_val[v];
}

uint32_t SpvEmitCtx::val_as_lane_b1(ValueId v) {
    if (!v)
        return cbool(false);
    if (is_lane_only_mask(v))
        return val(v);
    const IrInst& ins = ir.insts[v];
    if (ins.ty == Ty::B1)
        return val(v);
    if (ins.op == Op::MaskConst) {
        const uint64_t full = ir.wave == 64 ? ~0ull : 0xffffffffull;
        const uint64_t bits = ins.imm & full;
        if (bits == 0)
            return cbool(false);
        if (bits == full)
            return cbool(true);
        return mask_lane_bit(val(v));
    }
    if (ins.op == Op::Undef)
        return cbool(false);
    if (ins.op == Op::MaskEntry && !ir.compute_shell) {
        if (ir.stage == Stage::mesh)
            return cbool(true);
        if (ir.stage == Stage::compute) {
            const uint64_t thr = uint64_t(ir.group[0]) * ir.group[1] * ir.group[2];
            if (thr > 0 && (thr % uint64_t(ir.wave)) == 0)
                return cbool(true);
        }
    }
    return mask_lane_bit(val(v));
}

void SpvEmitCtx::set_val(ValueId id, uint32_t spv_id) {
    block_val[id] = spv_id;
    block_val_gen[id] = cur_gen;
    if (spill_var[id])
        m.op0(spv::OpStore, {spill_var[id], spv_id});
    else if (t_spill && !t_spill->helper_depth)
        t_spill->defs.push_back({spv_id, uint32_t(m.code.size()), id});
}

void SpvEmitCtx::set_phi_val(ValueId id, uint32_t spv_id, std::vector<std::pair<uint32_t, uint32_t>>& deferred_stores) {
    block_val[id] = spv_id;
    block_val_gen[id] = cur_gen;
    if (spill_var[id])
        deferred_stores.push_back({spill_var[id], spv_id});
    else if (t_spill && !t_spill->helper_depth)
        t_spill->defs.push_back({spv_id, uint32_t(m.code.size()), id});
}

void SpvEmitCtx::set_tuple(ValueId id, const std::vector<uint32_t>& elems) {
    tuple_vals[id] = elems;
    auto it = tuple_spill_vars.find(id);
    if (it != tuple_spill_vars.end()) {
        for (size_t k = 0; k < elems.size() && k < it->second.size(); k++)
            if (it->second[k])
                m.op0(spv::OpStore, {it->second[k], elems[k]});
    }
}

void SpvEmitCtx::set_phi_tuple(ValueId id, const std::vector<uint32_t>& elems,
                               std::vector<std::pair<uint32_t, uint32_t>>& deferred_stores) {
    tuple_vals[id] = elems;
    block_val_gen[id] = cur_gen;
    auto it = tuple_spill_vars.find(id);
    if (it != tuple_spill_vars.end()) {
        for (size_t k = 0; k < elems.size() && k < it->second.size(); k++)
            if (it->second[k])
                deferred_stores.push_back({it->second[k], elems[k]});
    }
}

void SpvEmitCtx::set_tuple(ValueId id, std::initializer_list<uint32_t> elems) {
    set_tuple(id, std::vector<uint32_t>(elems));
}

uint32_t SpvEmitCtx::tuple_elem(ValueId tuple_id, uint8_t idx) {
    auto sit = tuple_spill_vars.find(tuple_id);
    if (sit != tuple_spill_vars.end() && idx < sit->second.size() && sit->second[idx]) {
        // Determine element type from the Extract user or default U32 (caller knows its type).
        const uint32_t var_id = sit->second[idx];
        // Note: tuple_spill_vars stores U32 or B1 vars; load with the exact type stored in tuple_spill_vars!
        // For intra-block extracts (99.9%), tuple_vals already has the exact SSA ID if in same block.
        if (gen_live(block_val_gen[tuple_id])) {
            auto vit = tuple_vals.find(tuple_id);
            if (vit != tuple_vals.end() && idx < vit->second.size())
                return vit->second[idx];
        }
        (void)var_id;
    }
    auto vit = tuple_vals.find(tuple_id);
    if (vit != tuple_vals.end() && idx < vit->second.size())
        return vit->second[idx];
    return c32(0);
}

// A side effect's guard: the lane's exec, and, when the loop guard is built in, that it has not tripped (every store,
// atomic, shared-memory write and export after a tripped guard is skipped). No branch when nothing can be false.
ExecGuard SpvEmitCtx::exec_guard_begin(ValueId exec_b1) {
    bool c = false;
    const bool always = !exec_b1 || (ir.is_const_bool(exec_b1, c) && c) || is_native_pixel_wqm_entry_b1(ir, exec_b1);
    if (always && !v_guard_tripped)
        return {};
    uint32_t cond = 0;
    if (v_guard_tripped)
        cond = un_op(spv::OpLogicalNot, t_bool, m.op(spv::OpLoad, t_bool, {v_guard_tripped}));
    if (!always)
        cond = cond ? bin_op(spv::OpLogicalAnd, t_bool, val(exec_b1), cond) : val(exec_b1);
    const uint32_t then_lbl = m.id(), merge_lbl = m.id();
    m.op0(spv::OpSelectionMerge, {merge_lbl, 0});
    m.op0(spv::OpBranchConditional, {cond, then_lbl, merge_lbl});
    m.label(then_lbl);
    cur_gen++;
    return {true, merge_lbl};
}

void SpvEmitCtx::exec_guard_end(const ExecGuard& eg) {
    if (!eg.active)
        return;
    m.op0(spv::OpBranch, {eg.merge});
    m.label(eg.merge);
    cur_gen++;
}

uint32_t SpvEmitCtx::lane_id() {
    if (spv_lane_id)
        return spv_lane_id;
    if (v_lane)
        return m.op(spv::OpLoad, t_u32, {v_lane});
    // A shell that declares no lane: lane 0 for every invocation would be a wrong answer, not a refusal.
    if (!failed) {
        failed = true;
        ref.reason = Reason::unsupported_construct;
        ref.offset = 0;
        ref.text = "lane_id";
        ref.detail = "a lane's index where the stage's shell declares none";
    }
    return c32(0);
}

uint32_t SpvEmitCtx::res_base() {
    return spv_res_base ? spv_res_base : push_member(0, t_u64);
}

uint32_t SpvEmitCtx::smp_base() {
    return spv_smp_base ? spv_smp_base : push_member(1, t_u64);
}

uint32_t SpvEmitCtx::safe_addr() {
    if (spv_safe_addr)
        return spv_safe_addr;
    if (ir.compute_shell && v_gin)
        return m.op(spv::OpLoad, t_u64, {v_gin});
    if (const auto it = writer_cache.find(kShellPushSafeKey); it != writer_cache.end())
        return push_member(it->second, t_u64);
    return c64(0);
}

uint32_t SpvEmitCtx::addr48_sign_ext(uint32_t lo_u32, uint32_t hi_u32) {
    // 32-bit sign-extend hi[15:0], then pack with UConvert + shl 32 + or (matching Op::Pack64).
    // Do NOT pack via OpCompositeConstruct %v2uint + OpBitcast %ulong: on RTX 5080 (driver 620.73.04),
    // that bitcast inside non-entry helper functions (xlat.mem.load_fmt* / store_fmt*, e.g. compute 22564)
    // hangs the GPU with NVRM Xid 109 (CTX SWITCH TIMEOUT).
    const uint32_t hi_shl = bin_op(spv::OpShiftLeftLogical, t_u32, hi_u32, c32(16));
    const uint32_t hi_ext = bin_op(spv::OpShiftRightArithmetic, t_u32, hi_shl, c32(16));
    const uint32_t lo64 = m.op(spv::OpUConvert, t_u64, {lo_u32});
    const uint32_t hi64 = m.op(spv::OpUConvert, t_u64, {hi_ext});
    return bin_op(spv::OpBitwiseOr, t_u64, lo64, bin_op(spv::OpShiftLeftLogical, t_u64, hi64, c32(32)));
}

uint32_t SpvEmitCtx::fp_fast_math(uint32_t id, uint32_t mode_bits) {
    // Allow explicit FPFastMathMode None (mode_bits == 0) when fast_math != 0 so guarded operations
    // (e.g. mul_legacy's OpFMul) override the entry point's FPFastMathDefault (NotNaN | NotInf | ...).
    if (!opts.caps.float_controls2 || (!mode_bits && !opts.fast_math))
        return id;
    m.decorate(id, spv::DecFPFastMathMode, {mode_bits});
    return id;
}

void SpvEmitCtx::float_rules(uint32_t entry_fn) {
    if (opts.caps.float_controls2)
        fc2_entry_fns_.push_back(entry_fn);
    else if (!opts.fast_math)
        spv::Module::put(m.modes, spv::OpExecutionMode, {entry_fn, spv::ModeSignedZeroInfNanPreserve, 32});
}

void SpvEmitCtx::preserve_f16_specials() {
    if (!opts.caps.float_controls2 && !opts.fast_math) // under fc2 or fast_math, no SignedZeroInfNanPreserve
        add_exec_mode(spv::ModeSignedZeroInfNanPreserve, {16});
}

void SpvEmitCtx::finish_float_rules() {
    if (fc2_entry_fns_.empty())
        return;
    m.capability(spv::CapFloatControls2);
    m.extension("SPV_KHR_float_controls2");
    // every float type of the module: a type left out would take the client API's default, not this module's rule
    std::vector<std::pair<uint32_t, uint32_t>> float_types; // (type_id, width)
    for (size_t i = 0; i < m.globals.size();) {
        const uint32_t wc = m.globals[i] >> 16;
        if (!wc)
            break;
        if ((m.globals[i] & 0xffffu) == spv::OpTypeFloat && wc >= 3)
            float_types.push_back({m.globals[i + 1], m.globals[i + 2]});
        i += wc;
    }
    const uint32_t strict = c32(0);
    uint32_t fm_bits = 0;
    if (opts.fast_math >= 1) {
        fm_bits = spv::FPFastMathNotNaN | spv::FPFastMathNotInf | spv::FPFastMathNSZ;
        if (allow_fp_contraction)
            fm_bits |= spv::FPFastMathAllowRecip | spv::FPFastMathAllowContract | spv::FPFastMathAllowReassoc |
                       spv::FPFastMathAllowTransform;
    }
    const uint32_t fast_id = fm_bits ? c32(fm_bits) : strict;
    for (uint32_t fn : fc2_entry_fns_)
        for (const auto& [ty, width] : float_types)
            spv::Module::put(m.modes, spv::OpExecutionModeId,
                             {fn, spv::ModeFPFastMathDefault, ty, width <= 32 ? fast_id : strict});
}

void SpvEmitCtx::emit_assume(uint32_t cond_bool) {
    if (!opts.caps.expect_assume || !cond_bool)
        return;
    m.capability(spv::CapExpectAssumeKHR);
    m.extension("SPV_KHR_expect_assume");
    m.op0(spv::OpAssumeTrueKHR, {cond_bool});
}

uint32_t SpvEmitCtx::ensure_lds() {
    if (!v_lds) {
        lds_words_ = ir.compute_shell ? kShellLdsWords : std::max(1u, (ir.lds_bytes + 3u) / 4u);
        if (lds_untyped()) {
            m.capability(spv::CapUntypedPointersKHR);
            m.capability(spv::CapWorkgroupMemoryExplicitLayoutKHR);
            m.extension("SPV_KHR_untyped_pointers");
            m.extension("SPV_KHR_workgroup_memory_explicit_layout");
            const uint32_t arr = m.t_array_plain(t_u32, lds_words_);
            m.decorate(arr, spv::DecArrayStride, {4});
            lds_blk_u32_ = m.id();
            spv::Module::put(m.globals, spv::OpTypeStruct, {lds_blk_u32_, arr});
            m.decorate(lds_blk_u32_, spv::DecBlock);
            m.member_decorate(lds_blk_u32_, 0, spv::DecOffset, {0});
            v_lds = m.untyped_variable(m.t_untyped_ptr(spv::Workgroup), spv::Workgroup, lds_blk_u32_);
            interface.push_back(v_lds);
        } else {
            bool want_null_init = false;
            if (opts.caps.zero_init_workgroup_mem && !ir.compute_shell) {
                if (!ir.lds_zero_computed || ir.builder) {
                    want_null_init = true;
                } else {
                    uint32_t dirty = 0;
                    for (const auto& [lo, hi] : ir.lds_zero_ranges)
                        if (lo < hi && lo < lds_words_)
                            dirty += std::min(hi, lds_words_) - lo;
                    want_null_init = dirty > 0 && dirty >= lds_words_ / 2u;
                }
            }
            const uint32_t arr_ty = m.t_array_plain(t_u32, lds_words_);
            if (want_null_init) {
                const uint32_t null_init = m.intern(46 /* OpConstantNull */, {arr_ty}, true);
                v_lds = m.id();
                spv::Module::put(m.globals, spv::OpVariable,
                                 {m.t_ptr(spv::Workgroup, arr_ty), v_lds, spv::Workgroup, null_init});
                interface.push_back(v_lds);
                lds_zero_init_ = true;
            } else {
                v_lds = add_workgroup_var(arr_ty);
            }
        }
    }
    return v_lds;
}

uint32_t SpvEmitCtx::lds_ptr(uint32_t word_idx) {
    const uint32_t arr = ensure_lds();
    if (lds_untyped())
        return m.op(spv::OpUntypedAccessChainKHR, m.t_untyped_ptr(spv::Workgroup),
                    {lds_blk_u32_, arr, c32(0), word_idx});
    return m.op(spv::OpAccessChain, m.t_ptr(spv::Workgroup, t_u32), {arr, word_idx});
}

uint32_t SpvEmitCtx::lds_ptr_u16(uint32_t half_idx) {
    const uint32_t arr = ensure_lds();
    if (!lds_blk_u16_) {
        const uint32_t u16 = t_u16_type();
        m.capability(spv::CapWorkgroupMemoryExplicitLayout16BitAccessKHR);
        const uint32_t a16 = m.t_array_plain(u16, lds_words_ * 2u);
        m.decorate(a16, spv::DecArrayStride, {2});
        lds_blk_u16_ = m.id();
        spv::Module::put(m.globals, spv::OpTypeStruct, {lds_blk_u16_, a16});
        m.decorate(lds_blk_u16_, spv::DecBlock);
        m.member_decorate(lds_blk_u16_, 0, spv::DecOffset, {0});
    }
    return m.op(spv::OpUntypedAccessChainKHR, m.t_untyped_ptr(spv::Workgroup), {lds_blk_u16_, arr, c32(0), half_idx});
}

uint32_t SpvEmitCtx::lds_ptr_v2(uint32_t pair_idx) {
    const uint32_t arr = ensure_lds();
    if (!lds_blk_v2_) {
        const uint32_t v2 = m.t_vec(t_u32, 2);
        const uint32_t av2 = m.t_array_plain(v2, std::max(1u, lds_words_ / 2u));
        m.decorate(av2, spv::DecArrayStride, {8});
        lds_blk_v2_ = m.id();
        spv::Module::put(m.globals, spv::OpTypeStruct, {lds_blk_v2_, av2});
        m.decorate(lds_blk_v2_, spv::DecBlock);
        m.member_decorate(lds_blk_v2_, 0, spv::DecOffset, {0});
    }
    return m.op(spv::OpUntypedAccessChainKHR, m.t_untyped_ptr(spv::Workgroup), {lds_blk_v2_, arr, c32(0), pair_idx});
}

uint32_t SpvEmitCtx::lds_load_u32(uint32_t word_idx) {
    const uint32_t p = lds_ptr(word_idx);
    if (lds_untyped()) {
        const uint32_t mask = spv::MemAligned | (vulkan_memory_model ? spv::MemNonPrivatePointer : 0u);
        return m.op(spv::OpLoad, t_u32, {p, mask, 4});
    }
    if (vulkan_memory_model)
        return m.op(spv::OpLoad, t_u32, {p, spv::MemNonPrivatePointer});
    return m.op(spv::OpLoad, t_u32, {p});
}

void SpvEmitCtx::lds_store_u32(uint32_t word_idx, uint32_t val) {
    const uint32_t p = lds_ptr(word_idx);
    if (lds_untyped()) {
        const uint32_t mask = spv::MemAligned | (vulkan_memory_model ? spv::MemNonPrivatePointer : 0u);
        m.op0(spv::OpStore, {p, val, mask, 4});
    } else if (vulkan_memory_model) {
        m.op0(spv::OpStore, {p, val, spv::MemNonPrivatePointer});
    } else {
        m.op0(spv::OpStore, {p, val});
    }
}

uint32_t SpvEmitCtx::wg_load_u32(uint32_t ptr) {
    if (vulkan_memory_model)
        return m.op(spv::OpLoad, t_u32, {ptr, spv::MemNonPrivatePointer});
    return m.op(spv::OpLoad, t_u32, {ptr});
}

void SpvEmitCtx::wg_store_u32(uint32_t ptr, uint32_t val) {
    if (vulkan_memory_model)
        m.op0(spv::OpStore, {ptr, val, spv::MemNonPrivatePointer});
    else
        m.op0(spv::OpStore, {ptr, val});
}

uint32_t SpvEmitCtx::push_member(uint32_t idx, uint32_t ty) {
    const uint32_t p = m.op(spv::OpAccessChain, m.t_ptr(spv::PushConstant, ty), {v_push, c32(idx)});
    return m.op(spv::OpLoad, ty, {p});
}

uint32_t SpvEmitCtx::shell_in_word(uint32_t word_idx) {
    const uint32_t base = m.op(spv::OpLoad, t_u64, {v_gin});
    const uint32_t off = bin_op(spv::OpIMul, t_u64, m.op(spv::OpUConvert, t_u64, {word_idx}), c64(4));
    const uint32_t ptr = m.op(spv::OpConvertUToPtr, t_pu32_psb(), {bin_op(spv::OpIAdd, t_u64, base, off)});
    const uint32_t mask = spv::MemAligned | (vulkan_memory_model ? spv::MemNonPrivatePointer : 0u);
    return m.op(spv::OpLoad, t_u32, {ptr, mask, 4});
}

uint32_t SpvEmitCtx::shell_out_ptr(uint32_t word_idx) {
    const uint32_t base = m.op(spv::OpLoad, t_u64, {v_gout});
    const uint32_t off = bin_op(spv::OpIMul, t_u64, m.op(spv::OpUConvert, t_u64, {word_idx}), c64(4));
    return m.op(spv::OpConvertUToPtr, t_pu32_psb(), {bin_op(spv::OpIAdd, t_u64, base, off)});
}

uint32_t SpvEmitCtx::flush_f32(uint32_t x, bool force) {
    if (opts.fast_math >= 1 || (opts.device_flushes_denormals && !force))
        return x;
    const uint32_t den = bin_op(spv::OpIEqual, t_bool, bin_op(spv::OpBitwiseAnd, t_u32, x, c32(0x7f800000u)), c32(0));
    return sel(t_u32, den, bin_op(spv::OpBitwiseAnd, t_u32, x, c32(0x80000000u)), x);
}

uint32_t SpvEmitCtx::f16_to_f32(uint32_t h) {
    const uint32_t v2 = glsl(G_UnpackHalf2x16, m.t_vec(t_f32, 2), {h});
    const uint32_t u = bitcast(t_u32, m.op(spv::OpCompositeExtract, t_f32, {v2, 0}));
    if (opts.fast_f16_cvt || opts.fast_math >= 1 || native_pc_fp())
        return u;
    const uint32_t is_nan =
        bin_op(spv::OpUGreaterThan, t_bool, bin_op(spv::OpBitwiseAnd, t_u32, h, c32(0x7fffu)), c32(0x7c00u));
    const uint32_t nan = bin_op(
        spv::OpBitwiseOr, t_u32,
        bin_op(spv::OpShiftLeftLogical, t_u32, bin_op(spv::OpBitwiseAnd, t_u32, h, c32(0x8000u)), c32(16)),
        bin_op(spv::OpBitwiseOr, t_u32, c32(0x7f800000u),
               bin_op(spv::OpShiftLeftLogical, t_u32, bin_op(spv::OpBitwiseAnd, t_u32, h, c32(0x3ffu)), c32(13))));
    return sel(t_u32, is_nan, nan, u);
}

uint32_t SpvEmitCtx::f16_to_f32_half(uint32_t word, bool hi) {
    if (opts.fast_f16_cvt || opts.fast_math >= 1 || native_pc_fp()) {
        const uint32_t v2 = glsl(G_UnpackHalf2x16, m.t_vec(t_f32, 2), {word});
        return bitcast(t_u32, m.op(spv::OpCompositeExtract, t_f32, {v2, hi ? 1u : 0u}));
    }
    const uint32_t h = hi ? bin_op(spv::OpShiftRightLogical, t_u32, word, c32(16))
                          : bin_op(spv::OpBitwiseAnd, t_u32, word, c32(0xffffu));
    return f16_to_f32(h);
}

uint32_t SpvEmitCtx::f32_to_f16_rne(uint32_t x) {
    if (opts.device_float16) {
        const uint32_t tf16 = t_f16_type();
        const uint32_t tu16 = t_u16_type();
        // Vulkan Shader mode forbids OpDecorate FPRoundingMode (Kernel-only); OpFConvert rounds under the entry
        // point's float16 controls (SignedZeroInfNanPreserve 16; IEEE-754 RNE on RTX/RADV/llvmpipe). Gate the fast
        // path on device_float16_szinp unless fast_math >= 1 (which drops SignedZeroInfNanPreserve 16).
        const bool fast_szinp =
            opts.fast_math >= 1 || ((opts.fast_f16_cvt || native_pc_fp()) && opts.device_float16_szinp);
        if (fast_szinp)
            preserve_f16_specials();
        const uint32_t h = m.op(OpFConvert, tf16, {bitcast(t_f32, x)});
        const uint32_t r = m.op(spv::OpUConvert, t_u32, {bitcast(tu16, h)});
        if (fast_szinp)
            return r;
        const uint32_t ax = bin_op(spv::OpBitwiseAnd, t_u32, x, c32(0x7fffffffu));
        const uint32_t is_nan = bin_op(spv::OpUGreaterThan, t_bool, ax, c32(0x7f800000u));
        const uint32_t sign =
            bin_op(spv::OpBitwiseAnd, t_u32, bin_op(spv::OpShiftRightLogical, t_u32, x, c32(16)), c32(0x8000u));
        const uint32_t nan = bin_op(spv::OpBitwiseOr, t_u32, sign,
                                    bin_op(spv::OpBitwiseOr, t_u32, c32(0x7e00u),
                                           bin_op(spv::OpBitwiseAnd, t_u32,
                                                  bin_op(spv::OpShiftRightLogical, t_u32, ax, c32(13)), c32(0x3ffu))));
        return sel(t_u32, is_nan, nan, r);
    }
    x = flush_f32(x);
    const uint32_t sign =
        bin_op(spv::OpBitwiseAnd, t_u32, bin_op(spv::OpShiftRightLogical, t_u32, x, c32(16)), c32(0x8000u));
    const uint32_t ax = bin_op(spv::OpBitwiseAnd, t_u32, x, c32(0x7fffffffu));
    const uint32_t e = bin_op(spv::OpShiftRightLogical, t_u32, ax, c32(23));
    const uint32_t mant = bin_op(spv::OpBitwiseAnd, t_u32, ax, c32(0x7fffffu));
    const uint32_t base =
        bin_op(spv::OpBitwiseOr, t_u32,
               bin_op(spv::OpShiftLeftLogical, t_u32, bin_op(spv::OpISub, t_u32, e, c32(112)), c32(10)),
               bin_op(spv::OpShiftRightLogical, t_u32, mant, c32(13)));
    auto rne = [&](uint32_t q, uint32_t rem, uint32_t half) {
        const uint32_t up =
            bin_op(spv::OpLogicalOr, t_bool, bin_op(spv::OpUGreaterThan, t_bool, rem, half),
                   bin_op(spv::OpLogicalAnd, t_bool, bin_op(spv::OpIEqual, t_bool, rem, half),
                          bin_op(spv::OpINotEqual, t_bool, bin_op(spv::OpBitwiseAnd, t_u32, q, c32(1)), c32(0))));
        return bin_op(spv::OpIAdd, t_u32, q, sel(t_u32, up, c32(1), c32(0)));
    };
    const uint32_t norm = rne(base, bin_op(spv::OpBitwiseAnd, t_u32, mant, c32(0x1fffu)), c32(0x1000u));
    const uint32_t sig = bin_op(spv::OpBitwiseOr, t_u32, mant, c32(0x800000u));
    const uint32_t s =
        glsl(G_UMin, t_u32, {bin_op(spv::OpISub, t_u32, c32(126), glsl(G_UMin, t_u32, {e, c32(126)})), c32(31)});
    const uint32_t q = bin_op(spv::OpShiftRightLogical, t_u32, sig, s);
    const uint32_t rem = bin_op(spv::OpBitwiseAnd, t_u32, sig,
                                bin_op(spv::OpISub, t_u32, bin_op(spv::OpShiftLeftLogical, t_u32, c32(1), s), c32(1)));
    const uint32_t dn =
        rne(q, rem, bin_op(spv::OpShiftLeftLogical, t_u32, c32(1), bin_op(spv::OpISub, t_u32, s, c32(1))));
    const uint32_t nan =
        bin_op(spv::OpBitwiseOr, t_u32, c32(0x7e00u),
               bin_op(spv::OpBitwiseAnd, t_u32, bin_op(spv::OpShiftRightLogical, t_u32, ax, c32(13)), c32(0x3ffu)));
    uint32_t r = sel(t_u32, bin_op(spv::OpULessThan, t_bool, ax, c32(0x38800000u)), dn, norm);
    r = sel(t_u32, bin_op(spv::OpULessThanEqual, t_bool, ax, c32(0x33000000u)), c32(0), r);
    r = sel(t_u32, bin_op(spv::OpUGreaterThanEqual, t_bool, ax, c32(0x477ff000u)), c32(0x7c00u), r);
    r = sel(t_u32, bin_op(spv::OpUGreaterThan, t_bool, ax, c32(0x7f800000u)), nan, r);
    return bin_op(spv::OpBitwiseOr, t_u32, sign, r);
}

uint32_t SpvEmitCtx::fma_f32(uint32_t a, uint32_t b, uint32_t cc, bool require_khr) {
    if (opts.device_fma || require_khr) {
        m.capability(spv::CapFMAKHR);
        m.extension("SPV_KHR_fma");
        require_extension(ext_shader_fma);
        return m.op(spv::OpFmaKHR, t_f32, {a, b, cc});
    }
    return glsl(G_Fma, t_f32, {a, b, cc});
}

uint32_t SpvEmitCtx::fma_f16(uint32_t a, uint32_t b, uint32_t cc, uint8_t round) {
    // On native stages (unless exact_mul_legacy oracle mode is requested), use single-rounded f32 FMA + f16 RNE
    // (0.5 ULP better accuracy than console RTZ, avoiding the 90-op branching TwoSum software RTZ refinement).
    if ((round & 3u) == 0u || opts.fast_math >= 1 || (!ir.compute_shell && !opts.debug.exact_mul_legacy))
        return f32_to_f16_rne(bitcast(t_u32, fma_f32(a, b, cc, true)));
    // Exact f16 RTZ of fl(a)*fl(b)+fl(c) in pure FP32 (zero CapFloat64): OpFmaKHR rounds once to f32, so the result
    // can cross an f16 grid point only when s lands exactly on an f16 grid point in [2^-24, 65504] (on_grid), where
    // an error-free TwoSum + FMA refinement determines whether R is strictly closer to zero than s.
    uint32_t fn = 0;
    if (auto it = writer_cache.find("ctx.fma_f16_rtz"); it != writer_cache.end()) {
        fn = it->second;
    } else {
        fn = build_helper(t_u32, {t_f32, t_f32, t_f32}, [&](const uint32_t* p) {
            auto fop = [&](uint16_t o, uint32_t x, uint32_t y) { return no_contraction(m.op(o, t_f32, {x, y})); };
            const uint32_t ufa = flush_f32(bitcast(t_u32, p[0]), true);
            const uint32_t ufb = flush_f32(bitcast(t_u32, p[1]), true);
            const uint32_t ufc = flush_f32(bitcast(t_u32, p[2]), true);
            const uint32_t fa = bitcast(t_f32, ufa), fb = bitcast(t_f32, ufb), fc = bitcast(t_f32, ufc);
            const uint32_t s = fma_f32(fa, fb, fc, true);
            const uint32_t us = bitcast(t_u32, s);
            const uint32_t sign = bin_op(spv::OpBitwiseAnd, t_u32, us, c32(0x80000000u));
            const uint32_t ax = bin_op(spv::OpBitwiseAnd, t_u32, us, c32(0x7fffffffu));
            const uint32_t es = bin_op(spv::OpShiftRightLogical, t_u32, ax, c32(23));
            auto below = [&](uint32_t v) {
                const uint32_t e = glsl(G_UMin, t_u32, {bin_op(spv::OpShiftRightLogical, t_u32, v, c32(23)), c32(113)});
                const uint32_t d = glsl(G_UMin, t_u32, {bin_op(spv::OpISub, t_u32, c32(126), e), c32(31)});
                return bin_op(spv::OpISub, t_u32, bin_op(spv::OpShiftLeftLogical, t_u32, c32(1), d), c32(1));
            };
            const uint32_t in_fin =
                bin_op(spv::OpLogicalAnd, t_bool, bin_op(spv::OpUGreaterThanEqual, t_bool, es, c32(103)),
                       bin_op(spv::OpULessThanEqual, t_bool, es, c32(142)));
            const uint32_t on_grid =
                bin_op(spv::OpLogicalAnd, t_bool, in_fin,
                       bin_op(spv::OpIEqual, t_bool, bin_op(spv::OpBitwiseAnd, t_u32, ax, below(ax)), c32(0)));
            const uint32_t pre = m.id(), l_fix = m.id(), mg = m.id();
            m.op0(spv::OpBranch, {pre});
            m.label(pre);
            m.op0(spv::OpSelectionMerge, {mg, 0});
            m.op0(spv::OpBranchConditional, {on_grid, l_fix, mg});
            m.label(l_fix);
            const uint32_t ea =
                bin_op(spv::OpBitwiseAnd, t_u32, bin_op(spv::OpShiftRightLogical, t_u32, ufa, c32(23)), c32(0xff));
            const uint32_t eb =
                bin_op(spv::OpBitwiseAnd, t_u32, bin_op(spv::OpShiftRightLogical, t_u32, ufb, c32(23)), c32(0xff));
            const uint32_t prod_nz = bin_op(spv::OpLogicalAnd, t_bool, bin_op(spv::OpINotEqual, t_bool, ea, c32(0)),
                                            bin_op(spv::OpINotEqual, t_bool, eb, c32(0)));
            const uint32_t tiny = bin_op(spv::OpULessThan, t_bool, bin_op(spv::OpIAdd, t_u32, ea, eb), c32(174));
            const uint32_t tz_tiny =
                bin_op(spv::OpINotEqual, t_bool,
                       bin_op(spv::OpBitwiseAnd, t_u32,
                              bin_op(spv::OpBitwiseXor, t_u32, bin_op(spv::OpBitwiseXor, t_u32, ufa, ufb), us),
                              c32(0x80000000u)),
                       c32(0));
            const uint32_t p_hi = fop(spv::OpFMul, fa, fb);
            const uint32_t p_lo = fma_f32(fa, fb, m.op(spv::OpFNegate, t_f32, {p_hi}), true);
            const uint32_t s0 = fop(spv::OpFAdd, p_hi, fc);
            const uint32_t bv = fop(spv::OpFSub, s0, p_hi);
            const uint32_t e0 =
                fop(spv::OpFAdd, fop(spv::OpFSub, p_hi, fop(spv::OpFSub, s0, bv)), fop(spv::OpFSub, fc, bv));
            const uint32_t ds = fop(spv::OpFSub, s0, s);
            // FastTwoSum(ds, e0): exact because either ds == 0 or |ds| >= 0.5*ulp(s0) >= |e0|.
            const uint32_t q_hi = fop(spv::OpFAdd, ds, e0);
            const uint32_t q_lo = fop(spv::OpFSub, e0, fop(spv::OpFSub, q_hi, ds));
            const uint32_t r_hi = fop(spv::OpFAdd, q_hi, p_lo);
            const uint32_t rb = fop(spv::OpFSub, r_hi, q_hi);
            const uint32_t r_lo =
                fop(spv::OpFAdd, fop(spv::OpFSub, q_hi, fop(spv::OpFSub, r_hi, rb)), fop(spv::OpFSub, p_lo, rb));
            const uint32_t neg_tail = m.op(spv::OpFNegate, t_f32, {fop(spv::OpFAdd, r_lo, q_lo)});
            const uint32_t neg_s = bin_op(spv::OpINotEqual, t_bool, sign, c32(0));
            const uint32_t tz_norm = sel(t_bool, neg_s, bin_op(OpFOrdGreaterThan, t_bool, r_hi, neg_tail),
                                         bin_op(OpFOrdLessThan, t_bool, r_hi, neg_tail));
            const uint32_t toward_zero =
                bin_op(spv::OpLogicalAnd, t_bool, prod_nz, sel(t_bool, tiny, tz_tiny, tz_norm));
            const uint32_t x_fix = sel(t_u32, toward_zero, bin_op(spv::OpISub, t_u32, ax, c32(1)), ax);
            m.op0(spv::OpBranch, {mg});
            m.label(mg);
            const uint32_t x = m.op(spv::OpPhi, t_u32, {ax, pre, x_fix, l_fix});
            uint32_t t = bin_op(spv::OpBitwiseAnd, t_u32, x, un_op(spv::OpNot, t_u32, below(x)));
            const uint32_t ex = bin_op(spv::OpShiftRightLogical, t_u32, x, c32(23));
            t = sel(t_u32, bin_op(spv::OpULessThan, t_bool, ex, c32(103)), c32(0), t);
            t = sel(t_u32, bin_op(spv::OpUGreaterThanEqual, t_bool, ex, c32(143)), c32(0x477fe000u), t);
            auto is_inf_nan = [&](uint32_t u) {
                return bin_op(spv::OpIEqual, t_bool, bin_op(spv::OpBitwiseAnd, t_u32, u, c32(0x7f800000u)),
                              c32(0x7f800000u));
            };
            const uint32_t any_nonfin = bin_op(spv::OpLogicalOr, t_bool, is_inf_nan(ufa),
                                               bin_op(spv::OpLogicalOr, t_bool, is_inf_nan(ufb), is_inf_nan(ufc)));
            const uint32_t keep_special =
                bin_op(spv::OpLogicalAnd, t_bool, bin_op(spv::OpIEqual, t_bool, es, c32(255)),
                       bin_op(spv::OpLogicalOr, t_bool, bin_op(spv::OpUGreaterThan, t_bool, ax, c32(0x7f800000u)),
                              any_nonfin));
            t = sel(t_u32, keep_special, ax, t);
            return f32_to_f16_rne(bin_op(spv::OpBitwiseOr, t_u32, sign, t));
        });
        writer_cache["ctx.fma_f16_rtz"] = fn;
    }
    return m.op(spv::OpFunctionCall, t_u32, {fn, a, b, cc});
}

} // namespace xlat::ir
