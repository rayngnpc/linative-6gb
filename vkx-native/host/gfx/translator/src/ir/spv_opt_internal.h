// Shared internal helpers for post-emit SPIR-V optimization passes (spv_gvn.cpp and spv_hoist.cpp):
// opcode predicates, operand iteration, expression keys, dominator-tree construction, and metadata stripping.
#pragma once

#include "spv_emit.h"

#include <cstdint>
#include <vector>

namespace xlat::ir::spv_opt {

// Local SPIR-V opcode constants not all listed in spirv.h.
enum : uint16_t {
    OpInBoundsAccessChain = 66,
    OpCompositeInsert = 82,
    OpConvertFToU = 109,
    OpConvertFToS = 110,
    OpConvertSToF = 111,
    OpSConvert = 114,
    OpFConvert = 115,
    OpSNegate = 126,
    OpUDiv = 134,
    OpSDiv = 135,
    OpFDiv = 136,
    OpUMod = 137,
    OpSRem = 138,
    OpSMod = 139,
    OpFRem = 140,
    OpFMod = 141,
    OpIAddCarry = 149,
    OpISubBorrow = 150,
    OpUMulExtended = 151,
    OpSMulExtended = 152,
    OpIsNan = 156,
    OpIsInf = 157,
    OpSGreaterThan = 173,
    OpSGreaterThanEqual = 175,
    OpSLessThan = 177,
    OpSLessThanEqual = 179,
    OpFOrdEqual = 180,
    OpFOrdLessThan = 184,
    OpFUnordGreaterThanEqual = 191,
    OpGlslFAbsSentinel = 0xff04,
    OpBitFieldInsert = 201,
    OpBitFieldSExtract = 202,
    OpBitReverse = 204,
    OpMemoryBarrier = 225,
    OpGroupNonUniformAll = 334,
    OpGroupNonUniformAny = 335,
    OpGroupNonUniformAllEqual = 336,
    OpGroupNonUniformBroadcast = 337,
    OpGroupNonUniformBroadcastFirst = 338,
    OpGroupNonUniformBallot = 339,
    OpGroupNonUniformBallotBitCount = 342,
    OpGroupNonUniformIAdd = 349,
    OpGroupNonUniformLogicalXor = 364,
    OpRayQueryInitializeKHR = 4473,
    OpRayQueryTerminateKHR = 4474,
    OpRayQueryGenerateIntersectionKHR = 4475,
    OpRayQueryConfirmIntersectionKHR = 4476,
    OpBeginInvocationInterlockEXT = 5364,
    OpEndInvocationInterlockEXT = 5365,
    OpDemoteToHelperInvocation = 5380,
    OpSetMeshOutputsEXT = 5295,
    OpConstantSampler = 45,
    OpConstantNull = 46,
    OpSpecConstantTrue = 48,
    OpSpecConstantFalse = 49,
    OpSpecConstantComposite = 51,
    OpSpecConstantOp = 52,
};

enum : uint32_t {
    DecBufferBlock = 3,
    DecVolatile = 21,
    DecCoherent = 22,
    BuiltInHelperInvocation = 23,
    MemVolatile = 1,
};

// Pure GLSL.std.450 extended instructions (excludes Modf=35, Frexp=51, InterpolateAt*=76..78).
inline bool is_pure_glsl450(uint32_t ext_op) {
    if (ext_op == 0 || ext_op > 81)
        return false;
    if (ext_op == 35 || ext_op == 51 || (ext_op >= 76 && ext_op <= 78))
        return false;
    return true;
}

inline bool is_pure_op(uint16_t op, const uint32_t* w, uint32_t wc, uint32_t glsl_ext_id) {
    switch (op) {
    case spv::OpAccessChain:
    case OpInBoundsAccessChain:
    case spv::OpConvertUToPtr:
    case spv::OpVectorExtractDynamic:
    case spv::OpVectorInsertDynamic:
    case spv::OpVectorShuffle:
    case spv::OpCompositeConstruct:
    case spv::OpCompositeExtract:
    case OpCompositeInsert:
    case OpConvertFToU:
    case OpConvertFToS:
    case OpConvertSToF:
    case spv::OpConvertUToF:
    case spv::OpUConvert:
    case OpSConvert:
    case OpFConvert:
    case spv::OpBitcast:
    case OpSNegate:
    case spv::OpFNegate:
    case spv::OpIAdd:
    case spv::OpFAdd:
    case spv::OpISub:
    case spv::OpFSub:
    case spv::OpIMul:
    case spv::OpFMul:
    case OpUDiv:
    case OpSDiv:
    case OpFDiv:
    case OpUMod:
    case OpSRem:
    case OpSMod:
    case OpFRem:
    case OpFMod:
    case OpIAddCarry:
    case OpISubBorrow:
    case OpUMulExtended:
    case OpSMulExtended:
    case spv::OpFmaKHR:
    case OpIsNan:
    case OpIsInf:
    case spv::OpLogicalEqual:
    case spv::OpLogicalNotEqual:
    case spv::OpLogicalOr:
    case spv::OpLogicalAnd:
    case spv::OpLogicalNot:
    case spv::OpSelect:
    case spv::OpIEqual:
    case spv::OpINotEqual:
    case spv::OpUGreaterThan:
    case OpSGreaterThan:
    case spv::OpUGreaterThanEqual:
    case OpSGreaterThanEqual:
    case spv::OpULessThan:
    case OpSLessThan:
    case spv::OpULessThanEqual:
    case OpSLessThanEqual:
    case spv::OpShiftRightLogical:
    case spv::OpShiftRightArithmetic:
    case spv::OpShiftLeftLogical:
    case spv::OpBitwiseOr:
    case spv::OpBitwiseXor:
    case spv::OpBitwiseAnd:
    case spv::OpNot:
    case OpBitFieldInsert:
    case OpBitFieldSExtract:
    case spv::OpBitFieldUExtract:
    case OpBitReverse:
    case spv::OpBitCount:
        return true;
    case spv::OpExtInst:
        return wc >= 5 && glsl_ext_id != 0 && w[3] == glsl_ext_id && is_pure_glsl450(w[4]);
    default:
        return op >= OpFOrdEqual && op <= OpFUnordGreaterThanEqual;
    }
}

// Non-trapping pure ops safe to hoist speculatively before a divergent selection header. Excludes OpConvertUToPtr
// (kept block-local next to OpLoad), div/mod (integer divide by zero is UB), dynamic vector indexing (could be OOB on
// inactive lanes), and OpAccessChain (gated separately by static in-bounds constant-index check).
inline bool is_hoistable_pure_op(uint16_t op, const uint32_t* w, uint32_t wc, uint32_t glsl_ext_id) {
    switch (op) {
    case spv::OpAccessChain:
    case OpInBoundsAccessChain:
    case spv::OpConvertUToPtr:
    case spv::OpVectorExtractDynamic:
    case spv::OpVectorInsertDynamic:
    case OpUDiv:
    case OpSDiv:
    case OpFDiv:
    case OpUMod:
    case OpSRem:
    case OpSMod:
    case OpFRem:
    case OpFMod:
        return false;
    default:
        return is_pure_op(op, w, wc, glsl_ext_id);
    }
}

// Integer / boolean binary ops that are strictly commutative (never FP).
inline bool is_commutative_int_bool(uint16_t op) {
    switch (op) {
    case spv::OpIAdd:
    case spv::OpIMul:
    case OpIAddCarry:
    case OpUMulExtended:
    case OpSMulExtended:
    case spv::OpLogicalEqual:
    case spv::OpLogicalNotEqual:
    case spv::OpLogicalOr:
    case spv::OpLogicalAnd:
    case spv::OpIEqual:
    case spv::OpINotEqual:
    case spv::OpBitwiseOr:
    case spv::OpBitwiseXor:
    case spv::OpBitwiseAnd:
        return true;
    default:
        return false;
    }
}

inline bool has_result_id(uint16_t op) {
    switch (op) {
    case spv::OpStore:
    case spv::OpImageWrite:
    case spv::OpEmitVertex:
    case spv::OpEndPrimitive:
    case spv::OpControlBarrier:
    case OpMemoryBarrier:
    case spv::OpAtomicStore:
    case spv::OpLoopMerge:
    case spv::OpSelectionMerge:
    case spv::OpLabel:
    case spv::OpBranch:
    case spv::OpBranchConditional:
    case spv::OpSwitch:
    case spv::OpReturn:
    case spv::OpReturnValue:
    case spv::OpUnreachable:
    case spv::OpFunctionEnd:
    case OpBeginInvocationInterlockEXT:
    case OpEndInvocationInterlockEXT:
    case OpDemoteToHelperInvocation:
    case OpSetMeshOutputsEXT:
    case OpRayQueryInitializeKHR:
    case OpRayQueryTerminateKHR:
    case OpRayQueryGenerateIntersectionKHR:
    case OpRayQueryConfirmIntersectionKHR:
    case spv::OpAssumeTrueKHR:
        return false;
    default:
        return true;
    }
}

inline bool is_atomic_write(uint16_t op) {
    return op >= spv::OpAtomicStore && op <= spv::OpAtomicXor;
}

// Call fn(word_index) for every ID operand (excluding result type w[1] and result ID w[2], and excluding all
// literal words and label definitions).
template <class Fn> inline void for_each_id_operand(uint16_t op, uint32_t wc, Fn&& fn) {
    switch (op) {
    case spv::OpFunction:
    case spv::OpFunctionParameter:
    case spv::OpFunctionEnd:
    case spv::OpLabel:
    case spv::OpSelectionMerge:
    case spv::OpLoopMerge:
    case spv::OpBranch:
    case spv::OpReturn:
    case spv::OpUnreachable:
    case spv::OpEmitVertex:
    case spv::OpEndPrimitive:
    case OpBeginInvocationInterlockEXT:
    case OpEndInvocationInterlockEXT:
    case OpDemoteToHelperInvocation:
        return;
    case spv::OpBranchConditional:
        if (wc > 1)
            fn(1); // cond (labels at 2, 3 are never replaced; weights at 4.. are literals)
        return;
    case spv::OpSwitch:
        if (wc > 1)
            fn(1); // selector (labels are never replaced; case values are literals)
        return;
    case spv::OpReturnValue:
    case spv::OpAssumeTrueKHR:
        if (wc > 1)
            fn(1);
        return;
    case OpSetMeshOutputsEXT:
        if (wc > 1)
            fn(1);
        if (wc > 2)
            fn(2);
        return;
    case spv::OpStore:
        if (wc > 1)
            fn(1);
        if (wc > 2)
            fn(2);
        if (wc >= 6)
            fn(5); // MakePointerAvailable Scope <id> after Aligned <align>
        return;    // w[3..4] are memory operand / alignment literals
    case spv::OpImageWrite:
        for (uint32_t k = 1; k < wc && k < 4; k++)
            fn(k);
        for (uint32_t k = 5; k < wc; k++)
            fn(k); // w[4] is ImageOperands literal bitmask
        return;
    case spv::OpControlBarrier:
    case OpMemoryBarrier:
    case spv::OpAtomicStore:
    case OpRayQueryInitializeKHR:
    case OpRayQueryTerminateKHR:
    case OpRayQueryGenerateIntersectionKHR:
    case OpRayQueryConfirmIntersectionKHR:
        for (uint32_t k = 1; k < wc; k++)
            fn(k);
        return;
    case spv::OpVariable:
        if (wc > 4)
            fn(4); // initializer ID; w[3] is StorageClass literal
        return;
    case spv::OpUntypedVariableKHR:
        for (uint32_t k = 4; k < wc; k++)
            fn(k); // optional DataType/Initializer IDs; w[3] is StorageClass literal
        return;
    case spv::OpLoad:
        if (wc > 3)
            fn(3); // ptr ID; w[4..5] are memory operand / alignment literals
        if (wc >= 7)
            fn(6); // MakePointerVisible Scope <id> after Aligned <align>
        return;
    case spv::OpExtInst:
        if (wc > 3)
            fn(3); // ext set ID; w[4] is ext_op literal
        for (uint32_t k = 5; k < wc; k++)
            fn(k);
        return;
    case spv::OpCompositeExtract:
        if (wc > 3)
            fn(3); // composite ID; w[4..] are index literals
        return;
    case OpCompositeInsert:
    case spv::OpVectorShuffle:
        if (wc > 3)
            fn(3);
        if (wc > 4)
            fn(4); // w[5..] are index/component literals
        return;
    case spv::OpImageSampleImplicitLod:
    case spv::OpImageSampleExplicitLod:
    case spv::OpImageFetch:
    case spv::OpImageRead:
        if (wc > 3)
            fn(3);
        if (wc > 4)
            fn(4);
        for (uint32_t k = 6; k < wc; k++)
            fn(k); // w[5] is ImageOperands literal bitmask
        return;
    case spv::OpImageSampleDrefImplicitLod:
    case spv::OpImageSampleDrefExplicitLod:
    case spv::OpImageGather:
    case spv::OpImageDrefGather:
        for (uint32_t k = 3; k < wc && k < 6; k++)
            fn(k);
        for (uint32_t k = 7; k < wc; k++)
            fn(k); // w[6] is ImageOperands literal bitmask
        return;
    case spv::OpRawAccessChainNV:
        for (uint32_t k = 3; k < wc && k < 7; k++)
            fn(k); // Base, ByteStride, Index, Offset; w[7] is RawAccessChainOperands literal
        return;
    case spv::OpSDot:
    case spv::OpUDot:
        if (wc > 3)
            fn(3);
        if (wc > 4)
            fn(4); // w[5] is optional PackedVectorFormat literal
        return;
    case spv::OpPhi:
        for (uint32_t k = 3; k + 1 < wc; k += 2)
            fn(k); // value ID (w[k+1] is predecessor label)
        return;
    default:
        if (op == OpGroupNonUniformBallotBitCount ||
            (op >= OpGroupNonUniformIAdd && op <= OpGroupNonUniformLogicalXor)) {
            if (wc > 3)
                fn(3); // Scope ID; w[4] is GroupOperation literal
            for (uint32_t k = 5; k < wc; k++)
                fn(k);
            return;
        }
        // All remaining instructions emitted in functions have result type w[1], result ID w[2], and ID operands
        // w[3..].
        for (uint32_t k = 3; k < wc; k++)
            fn(k);
        return;
    }
}

struct ExprKey {
    uint16_t op = 0;
    uint32_t ty = 0;
    uint32_t deco_cls = 0;
    // Fixed inline buffer for up to 6 operands (covers >99% of ops without heap alloc); extra overflows into `ext`.
    uint32_t n = 0;
    uint32_t inl[6] = {};
    std::vector<uint32_t> ext;
    size_t h = 0;

    void add(uint32_t v) {
        if (n < 6)
            inl[n] = v;
        else
            ext.push_back(v);
        n++;
    }

    void finish_hash() {
        uint64_t x = (uint64_t(op) << 32) ^ (uint64_t(ty) * 0x9e3779b97f4a7c15ull) ^
                     (uint64_t(deco_cls) * 0xbf58476d1ce4e5b9ull) ^ uint64_t(n);
        const uint32_t m = n < 6 ? n : 6;
        for (uint32_t i = 0; i < m; i++)
            x ^= inl[i] + 0x9e3779b97f4a7c15ull + (x << 6) + (x >> 2);
        for (uint32_t v : ext)
            x ^= v + 0x9e3779b97f4a7c15ull + (x << 6) + (x >> 2);
        h = size_t(x ^ (x >> 33));
    }

    bool operator==(const ExprKey& o) const {
        if (h != o.h || op != o.op || ty != o.ty || deco_cls != o.deco_cls || n != o.n)
            return false;
        const uint32_t m = n < 6 ? n : 6;
        for (uint32_t i = 0; i < m; i++)
            if (inl[i] != o.inl[i])
                return false;
        return ext == o.ext;
    }
};

struct ExprHash {
    size_t operator()(const ExprKey& k) const { return k.h; }
};

struct BlockSpan {
    size_t start = 0; // word index of OpLabel
    size_t end = 0;   // word index one past terminator
};

struct FnSpan {
    size_t start = 0;
    size_t end = 0; // word index one past OpFunctionEnd
};

struct UndoEntry {
    ExprKey key;
    uint32_t prev_val = 0; // 0 = did not exist before
};

struct SpvDomTree {
    std::vector<int32_t> rpo_num;
    std::vector<uint32_t> order;
    std::vector<int32_t> idom;
    std::vector<std::vector<uint32_t>> dom_kids;
    std::vector<int32_t> tin;
    std::vector<int32_t> tout;

    bool dominates(int32_t a, int32_t b) const {
        return a >= 0 && b >= 0 && tin[a] >= 0 && tin[b] >= 0 && tin[a] <= tin[b] && tout[b] <= tout[a];
    }
};

// Shared RPO + Cooper-Harvey-Kennedy immediate dominators + dominator children + Euler-tour O(1) dominance queries.
SpvDomTree build_dom_tree(size_t nb, const std::vector<std::vector<uint32_t>>& succ,
                          const std::vector<std::vector<uint32_t>>& pred);

// Strip OpDecorate / OpName targeting any ID marked in `dropped_ids`.
void strip_removed_meta(spv::Module& m, const std::vector<uint8_t>& dropped_ids);

struct HoistCtx {
    uint32_t glsl_ext_id = 0;
    uint32_t init_bound = 0;
    const std::vector<uint8_t>& is_const;
    const std::vector<uint64_t>& const_val;
    const std::vector<uint32_t>& id_type;
    const std::vector<uint8_t>& int_ty_words;
    const std::vector<uint32_t>& root_var;
    const std::vector<uint32_t>& root_sc;
    const std::vector<uint8_t>& var_volatile;
    const std::vector<uint8_t>& var_written;
    const std::vector<uint32_t>& var_set;
    const std::vector<uint32_t>& var_binding;
};

// Hoist pure warp-uniform ops (and statically in-bounds immutable PushConstant / set-2 Uniform loads) out of small,
// acyclic, barrier-free divergent OpSelectionMerge arms to right before the header's OpSelectionMerge, then CSE any
// newly-dominating hoisted duplicates along the dominator tree.
void hoist_divergent_uniform_ops(spv::Module& m, const HoistCtx& ctx);

enum : uint8_t { TK_Other = 0, TK_Bool = 1, TK_Int = 2, TK_Float = 3 };

inline bool bit_get(const uint64_t* w, uint32_t bit) {
    return (w[bit >> 6] >> (bit & 63u)) & 1ull;
}
inline void bit_set(uint64_t* w, uint32_t bit) {
    w[bit >> 6] |= 1ull << (bit & 63u);
}

// Collect [OpFunction, OpFunctionEnd] word spans across a SPIR-V code section.
inline std::vector<FnSpan> collect_spv_funcs(const std::vector<uint32_t>& code) {
    std::vector<FnSpan> out;
    size_t fs = 0;
    bool in_f = false;
    for (size_t i = 0; i < code.size();) {
        const uint32_t wc = code[i] >> 16, op = code[i] & 0xffff;
        if (!wc || i + wc > code.size())
            break;
        if (op == spv::OpFunction) {
            fs = i;
            in_f = true;
        } else if (op == spv::OpFunctionEnd && in_f) {
            out.push_back({fs, i + wc});
            in_f = false;
        }
        i += wc;
    }
    return out;
}

// Invoke `fn(target_label_id)` for every CFG target of a SPIR-V block terminator instruction.
template <typename F>
inline void for_each_term_target(const uint32_t* w, uint32_t wc, const std::vector<uint32_t>& id_ty,
                                 const std::vector<uint8_t>& int_ty_words, F&& fn) {
    if (!wc)
        return;
    const uint16_t op = uint16_t(w[0] & 0xffff);
    if (op == spv::OpBranch && wc >= 2) {
        fn(w[1]);
    } else if (op == spv::OpBranchConditional && wc >= 4) {
        fn(w[2]);
        fn(w[3]);
    } else if (op == spv::OpSwitch && wc >= 3) {
        fn(w[2]);
        const uint32_t sel = w[1];
        const uint32_t sty = sel < id_ty.size() ? id_ty[sel] : 0u;
        const uint32_t lw = sty < int_ty_words.size() ? int_ty_words[sty] : 1u;
        for (uint32_t k = 3u + lw; k < wc; k += lw + 1u)
            fn(w[k]);
    }
}

// Inter-procedural summary of functions that may terminate/kill/demote an invocation.
inline void compute_fn_may_term(const std::vector<uint32_t>& code, const std::vector<FnSpan>& funcs, uint32_t cur_bound,
                                std::vector<uint8_t>& fn_defined, std::vector<uint8_t>& fn_may_term) {
    constexpr uint16_t kKill = 252;
    constexpr uint16_t kTerminateInvocation = 4416;
    fn_defined.assign(cur_bound, 0);
    fn_may_term.assign(cur_bound, 0);
    std::vector<std::pair<uint32_t, uint32_t>> call_edges;
    for (const FnSpan& fn : funcs) {
        uint32_t fid = 0;
        for (size_t i = fn.start; i < fn.end;) {
            const uint32_t wc = code[i] >> 16;
            const uint16_t op = uint16_t(code[i] & 0xffff);
            if (!wc || i + wc > fn.end)
                break;
            if (op == spv::OpFunction && wc >= 3 && code[i + 2] < cur_bound) {
                fid = code[i + 2];
                fn_defined[fid] = 1;
            } else if (fid) {
                if (op == kKill || op == kTerminateInvocation || op == OpDemoteToHelperInvocation)
                    fn_may_term[fid] = 1;
                else if (op == spv::OpFunctionCall && wc >= 4) {
                    const uint32_t callee = code[i + 3];
                    if (callee >= cur_bound)
                        fn_may_term[fid] = 1;
                    else
                        call_edges.push_back({fid, callee});
                }
            }
            i += wc;
        }
    }
    for (bool ch = true; ch;) {
        ch = false;
        for (const auto& [caller, callee] : call_edges) {
            if (!fn_may_term[caller] && (!fn_defined[callee] || fn_may_term[callee])) {
                fn_may_term[caller] = 1;
                ch = true;
            }
        }
    }
}

// Structured-CFG subgroup-uniform control-flow analysis: returns `blk_sgu_cf[b] == 1` iff all lanes of a subgroup
// entering block 0 reach block `b` together (no enclosing divergent selection/loop and no preceding divergent
// OpReturn/OpKill/OpTerminateInvocation/OpDemoteToHelperInvocation). Walks enclosing dominator headers to resolve
// canonical `cont_latch_if` loop latches and `flat_ob`/loop `break`/`continue` scopes to their `OpLoopMerge` target
// without over-poisoning blocks after clean reconvergence.
inline std::vector<uint8_t> compute_structured_sgu_cf(size_t nb, const std::vector<std::vector<uint32_t>>& succ,
                                                      const SpvDomTree& dom, const std::vector<uint32_t>& blk_br_cond,
                                                      const std::vector<int32_t>& blk_merge,
                                                      const std::vector<uint8_t>& blk_has_kill,
                                                      const std::vector<uint8_t>& blk_exits,
                                                      const std::vector<uint8_t>* strict_sgu) {
    std::vector<uint8_t> blk_sgu_cf(nb, 0);
    std::vector<uint8_t> perm_div(nb, 0);
    std::vector<uint8_t> in_div_region(nb, 0);
    std::vector<uint8_t> vis(nb, 0);
    std::vector<uint32_t> q;
    for (uint32_t u : dom.order) {
        if (blk_has_kill[u]) {
            for (uint32_t s : succ[u])
                perm_div[s] = 1;
        }
        const uint32_t cond = blk_br_cond[u];
        const bool is_div_br = cond != 0u && (!strict_sgu || cond >= strict_sgu->size() || !(*strict_sgu)[cond]);
        if (!is_div_br)
            continue;

        // Walk up enclosing structured headers H = u, idom[u], ... until we find one whose merge block mblk
        // (dominated by H) contains all paths from succ[u] without escaping dom(H) or hitting an exit.
        int32_t h = int32_t(u);
        bool contained = false;
        bool leaked_exit = false;
        for (int step = 0; step < 32 && h >= 0; ++step) {
            const int32_t mblk = blk_merge[size_t(h)];
            if (mblk >= 0 && dom.dominates(h, mblk) && (h == int32_t(u) || !dom.dominates(mblk, int32_t(u)))) {
                std::fill(vis.begin(), vis.end(), 0);
                q.clear();
                bool escaped = false;
                bool hit_exit = false;
                for (uint32_t s : succ[u]) {
                    if (int32_t(s) == mblk)
                        continue;
                    if (!dom.dominates(h, int32_t(s))) {
                        escaped = true;
                        break;
                    }
                    if (!vis[s]) {
                        vis[s] = 1;
                        q.push_back(s);
                    }
                }
                for (size_t qi = 0; !escaped && qi < q.size(); ++qi) {
                    const uint32_t x = q[qi];
                    if (blk_exits[x]) {
                        hit_exit = true;
                        break;
                    }
                    for (uint32_t s : succ[x]) {
                        if (int32_t(s) == mblk)
                            continue;
                        if (!dom.dominates(h, int32_t(s))) {
                            escaped = true;
                            break;
                        }
                        if (!vis[s]) {
                            vis[s] = 1;
                            q.push_back(s);
                        }
                    }
                }
                if (hit_exit) {
                    leaked_exit = true;
                    break;
                }
                if (!escaped) {
                    for (uint32_t x : q)
                        in_div_region[x] = 1;
                    contained = true;
                    break;
                }
            }
            if (dom.idom[size_t(h)] == h)
                break;
            h = dom.idom[size_t(h)];
        }
        if (leaked_exit || !contained) {
            for (uint32_t s : succ[u])
                perm_div[s] = 1;
        }
    }
    std::vector<uint32_t> pq;
    for (uint32_t b : dom.order)
        if (perm_div[b])
            pq.push_back(b);
    for (size_t qi = 0; qi < pq.size(); ++qi) {
        for (uint32_t s : succ[pq[qi]]) {
            if (!perm_div[s]) {
                perm_div[s] = 1;
                pq.push_back(s);
            }
        }
    }
    for (uint32_t b : dom.order)
        if (!perm_div[b] && !in_div_region[b] && !blk_has_kill[b])
            blk_sgu_cf[b] = 1;
    return blk_sgu_cf;
}

// Module-wide metadata shared across post-GVN optimization phases (Steps 7..9).
struct GvnModuleInfo {
    uint32_t glsl_ext_id = 0;
    uint32_t bound = 0;
    uint32_t cur_bound = 0;
    bool mod_has_priv_state_cand = false;
    const std::vector<uint8_t>& pure_helper_fn;
    const std::vector<uint32_t>& ptr_pointee;
    const std::vector<uint8_t>& int_ty_words;
    const std::vector<uint8_t>& ty_kind;
    const std::vector<uint8_t>& ty_bits;
    const std::vector<uint32_t>& id_type;
    const std::vector<uint8_t>& is_const;
    const std::vector<uint64_t>& const_val;
    const std::vector<uint8_t>& is_f32_const;
    const std::vector<uint32_t>& f32_const_bits;
    const std::vector<uint32_t>& root_var;
    const std::vector<uint32_t>& root_sc;
    const std::vector<uint32_t>& var_ptr_ty;
    const std::vector<uint8_t>& var_volatile;
    std::vector<uint8_t> deco_bits;

    bool id_is_const(uint32_t id, uint64_t& out) const {
        if (id >= is_const.size() || !is_const[id])
            return false;
        out = const_val[id];
        return true;
    }

    void rebuild_deco_bits(const spv::Module& m) {
        cur_bound = m.bound;
        deco_bits.assign(cur_bound, 0);
        for (size_t i = 0; i < m.annots.size();) {
            const uint32_t wc = m.annots[i] >> 16, op = m.annots[i] & 0xffff;
            if (!wc || i + wc > m.annots.size())
                break;
            if (op == spv::OpDecorate && wc >= 3 && m.annots[i + 1] < cur_bound)
                deco_bits[m.annots[i + 1]] |= (m.annots[i + 2] == spv::DecNoContraction ? 1u : 2u);
            i += wc;
        }
    }
};

// Step 7: Pruned-SSA Function-slot promotion to OpPhi (spv_gvn_promote.cpp).
void gvn_promote_function_slots(spv::Module& m, GvnModuleInfo& info);

// Step 7a: Disjoint-region Function-variable slot coloring (spv_gvn_phi.cpp).
void gvn_color_function_slots(spv::Module& m, GvnModuleInfo& info);

// Step 7a2: State-refined SSA live-range kill fences (spv_gvn_kill_fences.cpp).
void gvn_insert_state_kill_fences(spv::Module& m, GvnModuleInfo& info);

// Step 7b: Post-mem2reg OpPhi simplification & complementary OpUndef-Phi coalescing (spv_gvn_phi.cpp).
void gvn_simplify_phis(spv::Module& m, GvnModuleInfo& info);

// Step 7c: Quad/subgroup-uniform convergent op GVN and dead-branch pruning (spv_gvn_uniform.cpp).
void gvn_fold_convergent_uniform_ops(spv::Module& m, GvnModuleInfo& info);

// Steps 8, 8.5, 8a, 8a2, 8b: Linear block fusion, diamond fusion, backward observed-condition OpSelect elimination,
// nested OpSelect flattening, and f32 denormal helper sharing (spv_gvn_select.cpp, spv_gvn_select_observed.cpp,
// spv_gvn_select_flatten.cpp).
void gvn_eliminate_observed_selects(spv::Module& m, GvnModuleInfo& info);
void gvn_flatten_nested_selects(spv::Module& m, GvnModuleInfo& info);
void gvn_fuse_blocks_and_simplify_selects(spv::Module& m, GvnModuleInfo& info);

// Step 8d: Pressure-gated live-range shortening over emitted SPIR-V functions (spv_live_range.cpp).
void shorten_loop_live_ranges(spv::Module& m, uint32_t glsl_ext_id, const std::vector<uint8_t>& init_var_volatile,
                              const std::vector<uint8_t>& init_var_written, const SpvOptConfig& cfg = {});

// Step 8e: Relieve uniform predicate (UP0..UP6) pressure on SM120 by rematerializing cheap bit-test bools at remote
// uses and packing excess long-lived subgroup-uniform bools into u32 bitmasks (spv_live_range_bools.cpp).
void pack_and_remat_uniform_bools(spv::Module& m, GvnModuleInfo& info);

// Step 9: Backward pure-instruction DCE and unused constant pruning (spv_gvn_select.cpp).
void gvn_dce_module(spv::Module& m, GvnModuleInfo& info, const std::vector<uint32_t>& saved_split_code);

} // namespace xlat::ir::spv_opt
