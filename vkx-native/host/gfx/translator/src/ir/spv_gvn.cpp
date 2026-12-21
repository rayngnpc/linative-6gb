// Dominator-tree Global Value Numbering (GVN) and read-only / intra-block load CSE over emitted SPIR-V functions.
//
// Operates directly on spv::Module::code right before m.finish():
//   1. Pure value instructions (arithmetic, bitwise, shifts, conversions, bitcasts, comparisons, selects,
//      composites, vector shuffles, pure GLSL.std.450 OpExtInst, OpAccessChain, OpConvertUToPtr) are
//      value-numbered along the exact dominator tree of each function, preserving all result decorations
//      (e.g. NoContraction, NonUniform) in the expression key. Commutative integer/boolean ops canonicalize
//      operand order; floating-point ops never commute (Section 6 NaN / signed-zero preservation).
//      Also folds collapsed OpSelect(c, x, x) -> x (undecorated).
//   2. Loads from immutable storage (PushConstant, UniformConstant, non-HelperInvocation Input, unwritten
//      non-BufferBlock Uniform, and unwritten Private tables such as xlat.mem.fmt_lut / xlat.mem.code) are
//      value-numbered across the dominator tree.
//   3. Intra-block load CSE and store-to-load forwarding for Function and mutable Private variables (such as
//      spill slots and shell scratch vars), invalidated precisely per root variable on OpStore / OpAtomic* and
//      conservatively on OpFunctionCall.
//   4. Never value-numbers OpSampledImage (SPIR-V requires same-block consumption), subgroup/quad/derivative
//      ops, image ops, PhysicalStorageBuffer loads, atomics, barriers, or calls. Eliminated IDs are stripped
//      from m.annots and m.debug so the output remains 100% spirv-val clean.
#include "spv_opt_internal.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xlat::ir {

namespace {

using namespace spv_opt;

struct LocalLoadKey {
    uint32_t ty = 0;
    uint32_t ptr = 0;
    uint32_t mem_mask = 0;
    uint32_t mem_align = 0;

    bool operator==(const LocalLoadKey& o) const {
        return ty == o.ty && ptr == o.ptr && mem_mask == o.mem_mask && mem_align == o.mem_align;
    }
};

struct LocalLoadHash {
    size_t operator()(const LocalLoadKey& k) const {
        const uint64_t x = uint64_t(k.ptr) * 0x9e3779b97f4a7c15ull ^ (uint64_t(k.ty) << 32) ^
                           (uint64_t(k.mem_mask) << 16) ^ k.mem_align;
        return size_t(x ^ (x >> 33));
    }
};

// Map each decorated result ID to a canonical decoration-set class ID (0 = undecorated) with exact equality.
struct DecoTable {
    std::vector<uint32_t> cls; // [id] -> decoration class id (0 = none)

    void build(uint32_t bound, const std::vector<uint32_t>& annots) {
        cls.assign(bound, 0);
        std::unordered_map<uint32_t, std::vector<std::vector<uint32_t>>> per_id;
        for (size_t i = 0; i < annots.size();) {
            const uint32_t wc = annots[i] >> 16, op = annots[i] & 0xffff;
            if (!wc || i + wc > annots.size())
                break;
            if (op == spv::OpDecorate && wc >= 3) {
                const uint32_t tgt = annots[i + 1];
                if (tgt < bound)
                    per_id[tgt].emplace_back(annots.begin() + ptrdiff_t(i + 2), annots.begin() + ptrdiff_t(i + wc));
            }
            i += wc;
        }
        if (per_id.empty())
            return;
        std::unordered_map<std::string, uint32_t> intern;
        uint32_t next_cls = 1;
        for (auto& [id, decs] : per_id) {
            std::sort(decs.begin(), decs.end());
            std::string key;
            for (const auto& d : decs) {
                const uint32_t sz = uint32_t(d.size());
                key.append(reinterpret_cast<const char*>(&sz), 4);
                key.append(reinterpret_cast<const char*>(d.data()), d.size() * 4);
            }
            auto [it, ins] = intern.emplace(std::move(key), next_cls);
            if (ins)
                next_cls++;
            cls[id] = it->second;
        }
    }
};

} // namespace

void gvn_spirv_module(spv::Module& m, const SpvOptConfig& cfg) {
    if (m.code.empty())
        return;
    const uint32_t bound = m.bound;
    if (bound <= 1)
        return;

    // 1. Find GLSL.std.450 import ID and known side-effect-free pure helper functions (e.g. xlat.mem.fmt_meta).
    uint32_t glsl_ext_id = 0;
    for (size_t i = 0; i < m.imports.size();) {
        const uint32_t wc = m.imports[i] >> 16, op = m.imports[i] & 0xffff;
        if (!wc || i + wc > m.imports.size())
            break;
        if (op == spv::OpExtInstImport && wc >= 3) {
            const char* nm = reinterpret_cast<const char*>(&m.imports[i + 2]);
            if (strncmp(nm, "GLSL.std.450", 12) == 0)
                glsl_ext_id = m.imports[i + 1];
        }
        i += wc;
    }
    std::vector<uint8_t> pure_helper_fn(bound, 0);
    for (size_t i = 0; i < m.debug.size();) {
        const uint32_t wc = m.debug[i] >> 16, op = m.debug[i] & 0xffff;
        if (!wc || i + wc > m.debug.size())
            break;
        if (op == spv::OpName && wc >= 3 && m.debug[i + 1] < bound) {
            const char* nm = reinterpret_cast<const char*>(&m.debug[i + 2]);
            if (strcmp(nm, "xlat.mem.fmt_meta") == 0 || strcmp(nm, "xlat.fp.mul_legacy") == 0 ||
                strcmp(nm, "xlat.rt.tlas_lookup") == 0)
                pure_helper_fn[m.debug[i + 1]] = 1;
        }
        i += wc;
    }

    // 2. Scan globals for pointer types, scalar types/widths, integer/bool constants, and global variables.
    std::vector<uint32_t> ptr_pointee(bound, 0);
    std::vector<uint32_t> ptr_type_sc(bound, ~0u);
    std::vector<uint8_t> int_ty_words(bound, 1); // 2 for 64-bit integer types, 1 otherwise
    std::vector<uint8_t> ty_kind(bound, TK_Other);
    std::vector<uint8_t> ty_bits(bound, 0);
    std::vector<uint32_t> id_type(bound, 0);
    std::vector<uint8_t> is_const(bound, 0);
    std::vector<uint64_t> const_val(bound, 0);
    std::vector<uint8_t> is_f32_const(bound, 0);
    std::vector<uint32_t> f32_const_bits(bound, 0);
    std::vector<uint8_t> f32_clean(bound, 0); // guaranteed non-subnormal f32 (Rule 9: flush-known)
    struct ConstKey {
        uint32_t ty;
        uint64_t val;
        bool operator==(const ConstKey& o) const { return ty == o.ty && val == o.val; }
    };
    struct ConstHash {
        size_t operator()(const ConstKey& k) const {
            const uint64_t x = uint64_t(k.ty) * 0x9e3779b97f4a7c15ull ^ (k.val * 0xbf58476d1ce4e5b9ull);
            return size_t(x ^ (x >> 33));
        }
    };
    std::unordered_map<ConstKey, uint32_t, ConstHash> const_intern;
    std::vector<uint32_t> root_var(bound, 0);
    std::vector<uint32_t> root_sc(bound, ~0u);
    std::vector<uint32_t> var_ptr_ty(bound, 0);
    std::vector<uint8_t> var_volatile(bound, 0);
    std::vector<uint8_t> var_written(bound, 0);
    std::vector<uint8_t> type_buffer_block(bound, 0);

    for (size_t i = 0; i < m.globals.size();) {
        const uint32_t wc = m.globals[i] >> 16, op = m.globals[i] & 0xffff;
        if (!wc || i + wc > m.globals.size())
            break;
        if (op == spv::OpTypeBool && wc >= 2 && m.globals[i + 1] < bound) {
            ty_kind[m.globals[i + 1]] = TK_Bool;
            ty_bits[m.globals[i + 1]] = 1;
        } else if (op == spv::OpTypeInt && wc >= 4 && m.globals[i + 1] < bound) {
            const uint32_t tid = m.globals[i + 1], wbits = m.globals[i + 2];
            int_ty_words[tid] = wbits > 32 ? 2 : 1;
            ty_kind[tid] = TK_Int;
            ty_bits[tid] = uint8_t(wbits <= 64 ? wbits : 0);
        } else if (op == spv::OpTypeFloat && wc >= 3 && m.globals[i + 1] < bound) {
            const uint32_t tid = m.globals[i + 1], wbits = m.globals[i + 2];
            ty_kind[tid] = TK_Float;
            ty_bits[tid] = uint8_t(wbits <= 64 ? wbits : 0);
        } else if (op == spv::OpTypePointer && wc >= 4 && m.globals[i + 1] < bound) {
            ptr_type_sc[m.globals[i + 1]] = m.globals[i + 2];
            ptr_pointee[m.globals[i + 1]] = m.globals[i + 3];
        } else if (op == spv::OpTypeUntypedPointerKHR && wc >= 3 && m.globals[i + 1] < bound) {
            ptr_type_sc[m.globals[i + 1]] = m.globals[i + 2];
        } else if ((op == spv::OpVariable || op == spv::OpUntypedVariableKHR) && wc >= 4 && m.globals[i + 2] < bound) {
            const uint32_t pty = m.globals[i + 1], vid = m.globals[i + 2], sc = m.globals[i + 3];
            root_var[vid] = vid;
            root_sc[vid] = sc;
            var_ptr_ty[vid] = pty;
            id_type[vid] = pty;
        } else if ((op == spv::OpConstantTrue || op == spv::OpConstantFalse || op == spv::OpConstant) && wc >= 3 &&
                   m.globals[i + 2] < bound) {
            const uint32_t cty = m.globals[i + 1], cid = m.globals[i + 2];
            id_type[cid] = cty;
            if (cty < bound && (ty_kind[cty] == TK_Bool || ty_kind[cty] == TK_Int)) {
                const uint8_t wb = ty_bits[cty];
                if (wb == 1 || wb == 32 || wb == 64) {
                    uint64_t val = 0;
                    bool ok = true;
                    if (op == spv::OpConstantTrue)
                        val = 1;
                    else if (op == spv::OpConstantFalse)
                        val = 0;
                    else if (wb <= 32 && wc >= 4)
                        val = m.globals[i + 3];
                    else if (wb == 64 && wc >= 5)
                        val = uint64_t(m.globals[i + 3]) | (uint64_t(m.globals[i + 4]) << 32);
                    else
                        ok = false;
                    if (ok) {
                        const uint64_t msk = wb == 64 ? ~uint64_t(0) : ((uint64_t(1) << wb) - 1ull);
                        val &= msk;
                        is_const[cid] = 1;
                        const_val[cid] = val;
                        const_intern.emplace(ConstKey{cty, val}, cid);
                    }
                }
            } else if (op == spv::OpConstant && cty < bound && ty_kind[cty] == TK_Float && ty_bits[cty] == 32 &&
                       wc >= 4) {
                const uint32_t bits = m.globals[i + 3];
                is_f32_const[cid] = 1;
                f32_const_bits[cid] = bits;
                const uint32_t mag = bits & 0x7fffffffu;
                if (mag == 0u || mag >= 0x00800000u)
                    f32_clean[cid] = 1;
            }
        } else if (op == spv::OpSpecConstant && wc >= 3 && m.globals[i + 2] < bound) {
            id_type[m.globals[i + 2]] = m.globals[i + 1];
        }
        i += wc;
    }

    auto width_mask = [](uint8_t wb) -> uint64_t { return wb == 64 ? ~uint64_t(0) : ((uint64_t(1) << wb) - 1ull); };
    auto get_const = [&](uint32_t cty, uint64_t val) -> uint32_t {
        if (cty >= bound)
            return 0;
        const uint8_t wb = ty_bits[cty];
        if (wb != 1 && wb != 32 && wb != 64)
            return 0;
        val &= width_mask(wb);
        const ConstKey ck{cty, val};
        if (auto it = const_intern.find(ck); it != const_intern.end())
            return it->second;
        const uint32_t cid = m.id();
        if (wb == 1)
            spv::Module::put(m.globals, val ? spv::OpConstantTrue : spv::OpConstantFalse, {cty, cid});
        else if (wb <= 32)
            spv::Module::put(m.globals, spv::OpConstant, {cty, cid, uint32_t(val)});
        else
            spv::Module::put(m.globals, spv::OpConstant, {cty, cid, uint32_t(val), uint32_t(val >> 32)});
        if (id_type.size() <= cid) {
            id_type.resize(cid + 1, 0);
            is_const.resize(cid + 1, 0);
            const_val.resize(cid + 1, 0);
        }
        id_type[cid] = cty;
        is_const[cid] = 1;
        const_val[cid] = val;
        const_intern.emplace(ck, cid);
        return cid;
    };
    auto id_is_const = [&](uint32_t id, uint64_t& out) -> bool {
        if (id < is_const.size() && is_const[id]) {
            out = const_val[id];
            return true;
        }
        return false;
    };

    // 3. Scan annotations for Volatile / Coherent / BufferBlock / BuiltIn HelperInvocation / DescriptorSet / Binding,
    //    plus exact deco classes.
    DecoTable decos;
    decos.build(bound, m.annots);
    std::vector<uint8_t> init_deco_bits(bound, 0);
    std::vector<uint32_t> var_set(bound, ~0u);
    std::vector<uint32_t> var_binding(bound, ~0u);
    for (size_t i = 0; i < m.annots.size();) {
        const uint32_t wc = m.annots[i] >> 16, op = m.annots[i] & 0xffff;
        if (!wc || i + wc > m.annots.size())
            break;
        if (op == spv::OpDecorate && wc >= 3) {
            const uint32_t tgt = m.annots[i + 1], dec = m.annots[i + 2];
            if (tgt < bound) {
                init_deco_bits[tgt] |= (dec == spv::DecNoContraction ? 1u : 2u);
                if (dec == DecVolatile || dec == DecCoherent)
                    var_volatile[tgt] = 1;
                else if (dec == DecBufferBlock)
                    type_buffer_block[tgt] = 1;
                else if (dec == spv::DecBuiltIn && wc >= 4 && m.annots[i + 3] == BuiltInHelperInvocation)
                    var_volatile[tgt] = 1;
                else if (dec == spv::DecDescriptorSet && wc >= 4)
                    var_set[tgt] = m.annots[i + 3];
                else if (dec == spv::DecBinding && wc >= 4)
                    var_binding[tgt] = m.annots[i + 3];
            }
        }
        i += wc;
    }
    for (uint32_t v = 1; v < bound; v++) {
        if (root_var[v] == v && var_ptr_ty[v] < bound) {
            const uint32_t pt = ptr_pointee[var_ptr_ty[v]];
            if (pt < bound && type_buffer_block[pt])
                var_volatile[v] = 1;
        }
    }

    // 4. First pass over m.code: collect function boundaries, result types, local OpVariables, OpAccessChain roots
    //    (iterated to fixed point in case blocks are out of RPO), and all writes / pointer escapes.
    std::vector<FnSpan> funcs;
    std::vector<std::pair<uint32_t, uint32_t>> ac_edges; // (res, base)
    std::vector<uint16_t> def_op(bound, 0);
    std::vector<uint32_t> def_a0(bound, 0), def_a1(bound, 0), def_a2(bound, 0);
    {
        size_t fn_start = 0;
        bool in_fn = false;
        for (size_t i = 0; i < m.code.size();) {
            const uint32_t wc = m.code[i] >> 16;
            const uint16_t op = uint16_t(m.code[i] & 0xffff);
            if (!wc || i + wc > m.code.size())
                return; // malformed safety guard
            if (op == spv::OpFunction) {
                fn_start = i;
                in_fn = true;
            } else if (op == spv::OpFunctionEnd && in_fn) {
                funcs.push_back({fn_start, i + wc});
                in_fn = false;
            } else if (has_result_id(op) && wc >= 3 && m.code[i + 2] < bound) {
                const uint32_t rid = m.code[i + 2];
                id_type[rid] = m.code[i + 1];
                if ((op == spv::OpBitcast || op == spv::OpLogicalNot || op == spv::OpNot) && wc == 4) {
                    def_op[rid] = op;
                    def_a0[rid] = m.code[i + 3];
                } else if ((op == OpIAddCarry || op == OpUMulExtended || op == OpFOrdLessThan || op == spv::OpFMul ||
                            op == spv::OpIAdd || op == spv::OpISub || op == spv::OpBitwiseAnd ||
                            op == spv::OpBitwiseOr || op == spv::OpBitwiseXor || op == spv::OpShiftRightLogical ||
                            op == spv::OpShiftLeftLogical || op == spv::OpLogicalAnd || op == spv::OpLogicalOr ||
                            (op >= spv::OpIEqual && op <= OpSLessThanEqual)) &&
                           wc == 5) {
                    def_op[rid] = op;
                    def_a0[rid] = m.code[i + 3];
                    def_a1[rid] = m.code[i + 4];
                } else if (op == spv::OpSelect && wc == 6) {
                    def_op[rid] = op;
                    def_a0[rid] = m.code[i + 3];
                    def_a1[rid] = m.code[i + 4];
                    def_a2[rid] = m.code[i + 5];
                } else if (op == spv::OpExtInst && wc == 6 && glsl_ext_id != 0 && m.code[i + 3] == glsl_ext_id &&
                           m.code[i + 4] == 4u) {
                    def_op[rid] = OpGlslFAbsSentinel;
                    def_a0[rid] = m.code[i + 5];
                }
                if (op == spv::OpVariable && wc >= 4) {
                    const uint32_t pty = m.code[i + 1], vid = m.code[i + 2], sc = m.code[i + 3];
                    root_var[vid] = vid;
                    root_sc[vid] = sc;
                    var_ptr_ty[vid] = pty;
                } else if ((op == spv::OpAccessChain || op == OpInBoundsAccessChain || op == spv::OpRawAccessChainNV) &&
                           wc >= 4 && m.code[i + 3] < bound) {
                    const uint32_t res = m.code[i + 2], base = m.code[i + 3];
                    if (root_var[base]) {
                        root_var[res] = root_var[base];
                        root_sc[res] = root_sc[base];
                    } else {
                        ac_edges.push_back({res, base});
                    }
                } else if (op == spv::OpUntypedAccessChainKHR && wc >= 5 && m.code[i + 4] < bound) {
                    const uint32_t res = m.code[i + 2], base = m.code[i + 4];
                    if (root_var[base]) {
                        root_var[res] = root_var[base];
                        root_sc[res] = root_sc[base];
                    } else {
                        ac_edges.push_back({res, base});
                    }
                }
            }
            i += wc;
        }
        // Propagate any out-of-order chained OpAccessChain roots to fixed point.
        for (bool ch = !ac_edges.empty(); ch;) {
            ch = false;
            for (const auto& [res, base] : ac_edges) {
                if (!root_var[res] && root_var[base]) {
                    root_var[res] = root_var[base];
                    root_sc[res] = root_sc[base];
                    ch = true;
                }
            }
        }

        // Conservative write / escape scan: track both specific root variables and unknown writes per storage class.
        bool unknown_priv_write = false, unknown_unif_write = false;
        auto mark_ptr_write = [&](uint32_t ptr) {
            if (ptr >= bound)
                return;
            if (const uint32_t rv = root_var[ptr]) {
                var_written[rv] = 1;
            } else {
                const uint32_t ty = id_type[ptr];
                const uint32_t sc = ty < bound ? ptr_type_sc[ty] : ~0u;
                if (sc == spv::Private)
                    unknown_priv_write = true;
                else if (sc == spv::Uniform)
                    unknown_unif_write = true;
            }
        };
        for (size_t i = 0; i < m.code.size();) {
            const uint32_t wc = m.code[i] >> 16;
            const uint16_t op = uint16_t(m.code[i] & 0xffff);
            if (!wc || i + wc > m.code.size())
                break;
            if (op == spv::OpStore && wc >= 3) {
                mark_ptr_write(m.code[i + 1]);
            } else if (is_atomic_write(op)) {
                const uint32_t ptr_idx = (op == spv::OpAtomicStore) ? 1u : 3u;
                if (wc > ptr_idx)
                    mark_ptr_write(m.code[i + ptr_idx]);
            } else if (op == spv::OpFunctionCall && wc > 4) {
                for (uint32_t k = 4; k < wc; k++)
                    mark_ptr_write(m.code[i + k]);
            }
            i += wc;
        }
        if (unknown_priv_write || unknown_unif_write) {
            for (uint32_t v = 1; v < bound; v++) {
                if (root_var[v] == v) {
                    if (unknown_priv_write && root_sc[v] == spv::Private)
                        var_written[v] = 1;
                    if (unknown_unif_write && root_sc[v] == spv::Uniform)
                        var_written[v] = 1;
                }
            }
        }
    }

    auto is_immutable_var = [&](uint32_t rv, uint32_t sc) -> bool {
        if (!rv || var_volatile[rv])
            return false;
        if (sc == spv::PushConstant || sc == spv::UniformConstant || sc == spv::Input)
            return true;
        if ((sc == spv::Uniform || sc == spv::Private) && !var_written[rv])
            return true;
        return false;
    };

    auto ptr_storage_class = [&](uint32_t ptr) -> uint32_t {
        if (ptr >= bound)
            return ~0u;
        if (root_sc[ptr] != ~0u)
            return root_sc[ptr];
        const uint32_t ty = id_type[ptr];
        return ty < bound ? ptr_type_sc[ty] : ~0u;
    };

    // 5. Run dominator-tree GVN + intra-block local load CSE independently per function.
    std::vector<uint32_t> rep(bound, 0);
    auto resolve = [&](uint32_t id) -> uint32_t {
        if (id >= bound || !rep[id])
            return id;
        uint32_t r = id;
        while (r < bound && rep[r])
            r = rep[r];
        while (id < bound && rep[id] && rep[id] != r) {
            const uint32_t nxt = rep[id];
            rep[id] = r;
            id = nxt;
        }
        return r;
    };

    std::vector<uint8_t> dead_word(m.code.size(), 0);
    struct InvCmpRewrite {
        uint16_t op;
        uint32_t a0, a1;
    };
    std::unordered_map<size_t, InvCmpRewrite> inv_cmp_rewrites;
    std::vector<uint32_t> init_use_cnt(bound, 0);
    for (size_t i = 0; i < m.code.size();) {
        const uint32_t wc = m.code[i] >> 16;
        const uint16_t op = uint16_t(m.code[i] & 0xffff);
        if (!wc || i + wc > m.code.size())
            break;
        for_each_id_operand(op, wc, [&](uint32_t k) {
            const uint32_t id = m.code[i + k];
            if (id < bound)
                init_use_cnt[id]++;
        });
        i += wc;
    }
    auto invert_icmp_op = [](uint16_t op) -> uint16_t {
        switch (op) {
        case spv::OpIEqual:
            return spv::OpINotEqual;
        case spv::OpINotEqual:
            return spv::OpIEqual;
        case spv::OpUGreaterThan:
            return spv::OpULessThanEqual;
        case spv::OpULessThanEqual:
            return spv::OpUGreaterThan;
        case spv::OpUGreaterThanEqual:
            return spv::OpULessThan;
        case spv::OpULessThan:
            return spv::OpUGreaterThanEqual;
        case OpSGreaterThan:
            return OpSLessThanEqual;
        case OpSLessThanEqual:
            return OpSGreaterThan;
        case OpSGreaterThanEqual:
            return OpSLessThan;
        case OpSLessThan:
            return OpSGreaterThanEqual;
        default:
            return 0;
        }
    };
    bool any_eliminated = false;

    std::unordered_map<ExprKey, uint32_t, ExprHash> dom_tbl;
    std::vector<UndoEntry> undo_stack;
    std::vector<int32_t> blk_of(bound, -1);

    for (const FnSpan& fn : funcs) {
        // Parse basic blocks inside this function.
        std::vector<BlockSpan> blocks;
        std::vector<uint32_t> fn_labels;
        for (size_t i = fn.start; i < fn.end;) {
            const uint32_t wc = m.code[i] >> 16, op = m.code[i] & 0xffff;
            if (!wc || i + wc > fn.end)
                break;
            if (op == spv::OpLabel && wc >= 2 && m.code[i + 1] < bound) {
                if (!blocks.empty())
                    blocks.back().end = i;
                blk_of[m.code[i + 1]] = int32_t(blocks.size());
                fn_labels.push_back(m.code[i + 1]);
                blocks.push_back({i, fn.end});
            } else if (op == spv::OpFunctionEnd && !blocks.empty()) {
                blocks.back().end = i;
            }
            i += wc;
        }
        const size_t nb = blocks.size();
        if (!nb)
            continue;

        // Build CFG edges and record conditional branch info for dominator-tree condition propagation.
        std::vector<std::vector<uint32_t>> succ(nb), pred(nb);
        std::vector<uint32_t> blk_br_cond5(nb, 0);
        std::vector<int32_t> blk_br_t5(nb, -1), blk_br_f5(nb, -1);
        for (size_t b = 0; b < nb; b++) {
            size_t last_off = blocks[b].start;
            for (size_t i = blocks[b].start; i < blocks[b].end;) {
                const uint32_t wc = m.code[i] >> 16;
                if (!wc || i + wc > blocks[b].end)
                    break;
                last_off = i;
                i += wc;
            }
            const uint32_t wc = m.code[last_off] >> 16, op = m.code[last_off] & 0xffff;
            auto add_edge = [&](uint32_t lbl) -> int32_t {
                if (lbl < bound && blk_of[lbl] >= 0) {
                    const uint32_t t = uint32_t(blk_of[lbl]);
                    succ[b].push_back(t);
                    pred[t].push_back(uint32_t(b));
                    return int32_t(t);
                }
                return -1;
            };
            if (op == spv::OpBranch && wc >= 2) {
                add_edge(m.code[last_off + 1]);
            } else if (op == spv::OpBranchConditional && wc >= 4) {
                blk_br_cond5[b] = m.code[last_off + 1];
                blk_br_t5[b] = add_edge(m.code[last_off + 2]);
                blk_br_f5[b] = add_edge(m.code[last_off + 3]);
            } else if (op == spv::OpSwitch && wc >= 3) {
                add_edge(m.code[last_off + 2]);
                const uint32_t sel = m.code[last_off + 1];
                const uint32_t lit_w = (sel < bound && id_type[sel] < bound) ? int_ty_words[id_type[sel]] : 1u;
                const uint32_t step = lit_w + 1u;
                for (uint32_t k = 3u + lit_w; k < wc; k += step)
                    add_edge(m.code[last_off + k]);
            }
        }

        const SpvDomTree dom = build_dom_tree(nb, succ, pred);
        const auto& dom_kids = dom.dom_kids;

        // Iterative dominator-tree DFS with scoped undo log and path-sensitive boolean condition propagation.
        // `OpConvertUToPtr` stays block-local (cleared on OpControlBarrier) so zero-cost 64-bit pointer casts never
        // stretch live ranges across blocks or barriers into scratch spills.
        dom_tbl.clear();
        undo_stack.clear();
        std::vector<int8_t> known_bool(bound, -1); // -1 = unknown, 0 = false, 1 = true along dominated branch arm
        std::vector<std::pair<uint32_t, int8_t>> kb_undo;
        auto assert_bool = [&](auto&& self, uint32_t cid, int8_t val, int depth) -> void {
            cid = resolve(cid);
            if (cid >= bound || known_bool[cid] != -1 || depth > 4)
                return;
            kb_undo.push_back({cid, known_bool[cid]});
            known_bool[cid] = val;
            if (decos.cls[cid] != 0u)
                return;
            const uint16_t dop = def_op[cid];
            if (dop == spv::OpLogicalNot) {
                self(self, def_a0[cid], int8_t(1 - val), depth + 1);
            } else if (dop == spv::OpLogicalAnd && val == 1) {
                self(self, def_a0[cid], 1, depth + 1);
                self(self, def_a1[cid], 1, depth + 1);
            } else if (dop == spv::OpLogicalOr && val == 0) {
                self(self, def_a0[cid], 0, depth + 1);
                self(self, def_a1[cid], 0, depth + 1);
            }
        };
        auto id_is_const_fn = [&](uint32_t id, uint64_t& out) -> bool {
            if (id_is_const(id, out))
                return true;
            if (id < bound && known_bool[id] >= 0) {
                out = uint64_t(known_bool[id]);
                return true;
            }
            return false;
        };

        auto spv_is_lnot = [&](uint32_t id, uint32_t& inner) -> bool {
            id = resolve(id);
            if (id < bound && def_op[id] == spv::OpLogicalNot && decos.cls[id] == 0u) {
                inner = resolve(def_a0[id]);
                return true;
            }
            return false;
        };
        auto spv_b1_implies = [&](auto&& self, uint32_t sub, uint32_t sup, int depth) -> bool {
            sub = resolve(sub);
            sup = resolve(sup);
            if (sub == sup)
                return true;
            if (depth >= 4 || sub >= bound || decos.cls[sub] != 0u)
                return false;
            if (def_op[sub] == spv::OpLogicalAnd)
                return self(self, def_a0[sub], sup, depth + 1) || self(self, def_a1[sub], sup, depth + 1);
            return false;
        };
        auto spv_b1_excludes = [&](auto&& self, uint32_t a, uint32_t b_id, int depth) -> bool {
            a = resolve(a);
            b_id = resolve(b_id);
            if (depth >= 4)
                return false;
            uint32_t na = 0, nb_id = 0;
            if (spv_is_lnot(a, na) && spv_b1_implies(spv_b1_implies, b_id, na, 0))
                return true;
            if (spv_is_lnot(b_id, nb_id) && spv_b1_implies(spv_b1_implies, a, nb_id, 0))
                return true;
            if (a < bound && def_op[a] == spv::OpLogicalAnd && decos.cls[a] == 0u) {
                if (self(self, def_a0[a], b_id, depth + 1) || self(self, def_a1[a], b_id, depth + 1))
                    return true;
            }
            if (b_id < bound && def_op[b_id] == spv::OpLogicalAnd && decos.cls[b_id] == 0u) {
                if (self(self, a, def_a0[b_id], depth + 1) || self(self, a, def_a1[b_id], depth + 1))
                    return true;
            }
            return false;
        };

        auto process_block = [&](uint32_t b) {
            std::unordered_map<LocalLoadKey, uint32_t, LocalLoadHash> local_loads;
            std::unordered_map<uint32_t, std::vector<LocalLoadKey>> local_by_var;
            std::vector<uint32_t> local_priv_vars;
            std::vector<uint32_t> local_func_vars;
            std::unordered_map<uint32_t, size_t> last_unread_store;
            std::unordered_map<ExprKey, uint32_t, ExprHash> local_u2p;

            auto invalidate_var = [&](uint32_t v) {
                auto it = local_by_var.find(v);
                if (it == local_by_var.end())
                    return;
                for (const auto& k : it->second)
                    local_loads.erase(k);
                it->second.clear();
            };

            auto invalidate_all_priv = [&]() {
                for (uint32_t pv : local_priv_vars)
                    invalidate_var(pv);
                local_priv_vars.clear();
            };

            auto invalidate_all_func = [&]() {
                for (uint32_t fv : local_func_vars)
                    invalidate_var(fv);
                local_func_vars.clear();
            };

            auto erase_unread_sc = [&](uint32_t target_sc) {
                for (auto it = last_unread_store.begin(); it != last_unread_store.end();) {
                    if (it->first < bound && root_sc[it->first] == target_sc)
                        it = last_unread_store.erase(it);
                    else
                        ++it;
                }
            };

            const size_t bend = blocks[b].end;
            for (size_t i = blocks[b].start; i < bend;) {
                const uint32_t wc = m.code[i] >> 16;
                uint16_t op = uint16_t(m.code[i] & 0xffff);
                if (!wc || i + wc > bend)
                    break;
                uint32_t* w = &m.code[i];

                if (op == spv::OpControlBarrier) {
                    local_u2p.clear();
                    i += wc;
                    continue;
                }

                if (op == spv::OpLoad && wc >= 4) {
                    const uint32_t rty = w[1], rid = w[2];
                    const uint32_t ptr = resolve(w[3]);
                    const uint32_t mem_mask = wc >= 5 ? w[4] : 0u;
                    const uint32_t mem_align = (wc >= 6 && (mem_mask & spv::MemAligned)) ? w[5] : 0u;
                    const bool is_vol = (mem_mask & MemVolatile) != 0;
                    const uint32_t rv = ptr < bound ? root_var[ptr] : 0u;
                    const uint32_t sc = ptr_storage_class(ptr);

                    if (rv)
                        last_unread_store.erase(rv);
                    else if (sc == spv::Private || sc == spv::Function)
                        erase_unread_sc(sc);

                    if (!is_vol && is_immutable_var(rv, sc)) {
                        ExprKey key;
                        key.op = op;
                        key.ty = rty;
                        key.deco_cls = rid < bound ? decos.cls[rid] : 0u;
                        key.add(ptr);
                        for (uint32_t k = 4; k < wc; k++)
                            key.add(w[k]);
                        key.finish_hash();
                        // Distance-bounded constant-cache GVN: in large functions, reuse Uniform / PushConstant loads
                        // within nearby blocks or from an outer loop into a deeper loop, but do not stretch a single
                        auto [it, ins] = dom_tbl.emplace(key, rid);
                        if (!ins) {
                            rep[rid] = it->second;
                            dead_word[i] = 1;
                            any_eliminated = true;
                        } else {
                            undo_stack.push_back({std::move(key), 0u});
                        }
                    } else if (!is_vol && rv && !var_volatile[rv] && (sc == spv::Function || sc == spv::Private) &&
                               (rid >= bound || decos.cls[rid] == 0u) && (wc <= 6) &&
                               (mem_mask == 0u || mem_mask == spv::MemAligned)) {
                        const LocalLoadKey lk{rty, ptr, mem_mask, mem_align};
                        auto it = local_loads.find(lk);
                        if (it != local_loads.end()) {
                            rep[rid] = it->second;
                            dead_word[i] = 1;
                            any_eliminated = true;
                        } else {
                            local_loads.emplace(lk, rid);
                            auto& vec = local_by_var[rv];
                            if (vec.empty()) {
                                if (sc == spv::Private)
                                    local_priv_vars.push_back(rv);
                                else if (sc == spv::Function)
                                    local_func_vars.push_back(rv);
                            }
                            vec.push_back(lk);
                        }
                    }
                } else if (op == spv::OpStore && wc >= 3) {
                    const uint32_t ptr = resolve(w[1]);
                    const uint32_t val = resolve(w[2]);
                    const uint32_t mem_mask = wc >= 4 ? w[3] : 0u;
                    const uint32_t mem_align = (wc >= 5 && (mem_mask & spv::MemAligned)) ? w[4] : 0u;
                    const bool is_vol = (mem_mask & MemVolatile) != 0;
                    const uint32_t rv = ptr < bound ? root_var[ptr] : 0u;
                    const uint32_t sc = ptr_storage_class(ptr);
                    const bool direct_local = !is_vol && rv && ptr == rv && !var_volatile[rv] &&
                                              (sc == spv::Function || sc == spv::Private) && (wc <= 5) &&
                                              (mem_mask == 0u || mem_mask == spv::MemAligned) && var_ptr_ty[rv] < bound;
                    const uint32_t pty = direct_local ? ptr_pointee[var_ptr_ty[rv]] : 0u;
                    if (direct_local && pty) {
                        const LocalLoadKey lk{pty, ptr, mem_mask, mem_align};
                        auto it = local_loads.find(lk);
                        if (it != local_loads.end() && resolve(it->second) == val) {
                            // Same-block no-op store: variable already holds `val`.
                            dead_word[i] = 1;
                            any_eliminated = true;
                            i += wc;
                            continue;
                        }
                        // Back-to-back direct overwrite of the entire variable with no intervening read.
                        if (auto sit = last_unread_store.find(rv); sit != last_unread_store.end()) {
                            dead_word[sit->second] = 1;
                            any_eliminated = true;
                        }
                    } else {
                        if (rv)
                            last_unread_store.erase(rv);
                        else if (sc == spv::Private || sc == spv::Function)
                            erase_unread_sc(sc);
                    }
                    if (rv)
                        invalidate_var(rv);
                    else if (sc == spv::Private)
                        invalidate_all_priv();
                    else if (sc == spv::Function)
                        invalidate_all_func();
                    // Same-block store-to-load forwarding for direct variable stores (ptr == rv).
                    if (direct_local && pty) {
                        const LocalLoadKey lk{pty, ptr, mem_mask, mem_align};
                        local_loads[lk] = val;
                        auto& vec = local_by_var[rv];
                        if (vec.empty()) {
                            if (sc == spv::Private)
                                local_priv_vars.push_back(rv);
                            else if (sc == spv::Function)
                                local_func_vars.push_back(rv);
                        }
                        vec.push_back(lk);
                        last_unread_store[rv] = i;
                    }
                } else if (is_atomic_write(op)) {
                    const uint32_t ptr_idx = (op == spv::OpAtomicStore) ? 1u : 3u;
                    if (wc > ptr_idx) {
                        const uint32_t ptr = resolve(w[ptr_idx]);
                        const uint32_t rv = ptr < bound ? root_var[ptr] : 0u;
                        const uint32_t sc = ptr_storage_class(ptr);
                        if (rv) {
                            invalidate_var(rv);
                            last_unread_store.erase(rv);
                        } else if (sc == spv::Private) {
                            invalidate_all_priv();
                            erase_unread_sc(spv::Private);
                        } else if (sc == spv::Function) {
                            invalidate_all_func();
                            erase_unread_sc(spv::Function);
                        }
                    }
                } else if (op == spv::OpFunctionCall) {
                    const uint32_t callee = wc >= 4 ? w[3] : 0u;
                    if (callee < bound && pure_helper_fn[callee]) {
                        const uint32_t rty = w[1], rid = w[2];
                        ExprKey key;
                        key.op = op;
                        key.ty = rty;
                        key.deco_cls = rid < bound ? decos.cls[rid] : 0u;
                        for (uint32_t k = 3; k < wc; k++)
                            key.add(resolve(w[k]));
                        key.finish_hash();
                        auto [it, ins] = dom_tbl.emplace(key, rid);
                        if (!ins) {
                            rep[rid] = it->second;
                            dead_word[i] = 1;
                            any_eliminated = true;
                        } else {
                            undo_stack.push_back({std::move(key), 0u});
                        }
                    } else {
                        invalidate_all_priv();
                        erase_unread_sc(spv::Private);
                        for (uint32_t k = 4; k < wc; k++) {
                            const uint32_t arg = resolve(w[k]);
                            if (arg < bound && root_var[arg]) {
                                invalidate_var(root_var[arg]);
                                last_unread_store.erase(root_var[arg]);
                            } else if (ptr_storage_class(arg) == spv::Function) {
                                invalidate_all_func();
                                erase_unread_sc(spv::Function);
                            }
                        }
                    }
                } else if (has_result_id(op) && wc >= 3 && is_pure_op(op, w, wc, glsl_ext_id)) {
                    const uint32_t rty = w[1], rid = w[2];
                    const uint32_t dcls = rid < bound ? decos.cls[rid] : 0u;

                    // Constant/identity folding, algebraic rewrites, and scalar OpBitcast roundtrip elimination for
                    // undecorated results.
                    if (dcls == 0u) {
                        uint32_t folded = 0;
                        const uint8_t rkind = rty < bound ? ty_kind[rty] : TK_Other;
                        const uint8_t rbits = rty < bound ? ty_bits[rty] : 0;

                        if (op == spv::OpBitcast && wc == 4 && (rkind == TK_Int || rkind == TK_Float)) {
                            const uint32_t src = resolve(w[3]);
                            const uint32_t sty = src < id_type.size() ? id_type[src] : 0u;
                            if (sty == rty) {
                                folded = src;
                            } else if (src < bound && def_op[src] == spv::OpBitcast && decos.cls[src] == 0u &&
                                       sty < bound && (ty_kind[sty] == TK_Int || ty_kind[sty] == TK_Float) &&
                                       ty_bits[sty] == rbits) {
                                const uint32_t inner = resolve(def_a0[src]);
                                if (inner < id_type.size() && id_type[inner] == rty)
                                    folded = inner;
                            }
                        } else if (op == spv::OpSelect && wc == 6) {
                            uint32_t cond = resolve(w[3]);
                            uint32_t t_val = resolve(w[4]);
                            uint32_t f_val = resolve(w[5]);
                            bool sel_rewritten = false;
                            for (int iter = 0; iter < 4; iter++) {
                                bool progress = false;
                                uint32_t inner_c = 0;
                                if (spv_is_lnot(cond, inner_c)) {
                                    cond = inner_c;
                                    std::swap(t_val, f_val);
                                    progress = sel_rewritten = true;
                                }
                                if (t_val < bound && def_op[t_val] == spv::OpSelect && decos.cls[t_val] == 0u) {
                                    const uint32_t tc = resolve(def_a0[t_val]);
                                    const uint32_t tt = resolve(def_a1[t_val]);
                                    const uint32_t tf = resolve(def_a2[t_val]);
                                    uint32_t tc_in = 0;
                                    if (spv_b1_implies(spv_b1_implies, cond, tc, 0)) {
                                        t_val = tt;
                                        progress = sel_rewritten = true;
                                    } else if ((spv_is_lnot(tc, tc_in) &&
                                                spv_b1_implies(spv_b1_implies, cond, tc_in, 0)) ||
                                               spv_b1_excludes(spv_b1_excludes, cond, tc, 0)) {
                                        t_val = tf;
                                        progress = sel_rewritten = true;
                                    } else if (tf == f_val && spv_b1_implies(spv_b1_implies, tc, cond, 0)) {
                                        cond = tc;
                                        t_val = tt;
                                        progress = sel_rewritten = true;
                                    }
                                }
                                if (f_val < bound && def_op[f_val] == spv::OpSelect && decos.cls[f_val] == 0u) {
                                    const uint32_t fc = resolve(def_a0[f_val]);
                                    const uint32_t ft = resolve(def_a1[f_val]);
                                    const uint32_t ff = resolve(def_a2[f_val]);
                                    uint32_t fc_in = 0;
                                    if (spv_b1_implies(spv_b1_implies, fc, cond, 0)) {
                                        f_val = ff;
                                        progress = sel_rewritten = true;
                                    } else if (spv_is_lnot(fc, fc_in) &&
                                               spv_b1_implies(spv_b1_implies, fc_in, cond, 0)) {
                                        f_val = ft;
                                        progress = sel_rewritten = true;
                                    } else if (ft == t_val && spv_b1_implies(spv_b1_implies, cond, fc, 0)) {
                                        t_val = f_val;
                                        progress = sel_rewritten = true;
                                    } else if (ff == t_val && spv_b1_excludes(spv_b1_excludes, cond, fc, 0)) {
                                        t_val = f_val;
                                        progress = sel_rewritten = true;
                                    }
                                }
                                if (!progress)
                                    break;
                            }
                            uint64_t cv = 0, tv = 0, fv = 0;
                            // Design 5.2: never strip a 64-bit address guard OpSelect(ok, addr, safe_word) using
                            // path-sensitive known_bool inside a conditional arm; only fold on a true constant cond.
                            const bool cond_const =
                                (rkind == TK_Int && rbits == 64) ? id_is_const(cond, cv) : id_is_const_fn(cond, cv);
                            if (t_val == f_val) {
                                folded = t_val;
                            } else if (cond_const) {
                                folded = cv ? t_val : f_val;
                            } else if (rkind == TK_Bool && id_is_const_fn(t_val, tv) && id_is_const_fn(f_val, fv) &&
                                       tv == 1 && fv == 0) {
                                folded = cond;
                            } else if (rkind == TK_Bool && t_val == cond && id_is_const_fn(f_val, fv) && fv == 0) {
                                folded = cond;
                            } else if (rkind == TK_Bool && f_val == cond && id_is_const_fn(t_val, tv) && tv == 1) {
                                folded = cond;
                            } else if (rkind == TK_Bool && ((id_is_const_fn(f_val, fv) && fv == 0) ||
                                                            (id_is_const_fn(t_val, tv) && tv == 1))) {
                                // Normalize OpSelect %bool %c %a %false -> OpLogicalAnd %c %a, and
                                // OpSelect %bool %c %true %a -> OpLogicalOr %c %a to expose implication chains.
                                const bool to_and = id_is_const_fn(f_val, fv) && fv == 0;
                                const uint16_t nop = to_and ? spv::OpLogicalAnd : spv::OpLogicalOr;
                                const uint32_t o0 = cond, o1 = to_and ? t_val : f_val;
                                ExprKey bkey;
                                bkey.op = nop;
                                bkey.ty = rty;
                                bkey.deco_cls = 0u;
                                bkey.add(o0 < o1 ? o0 : o1);
                                bkey.add(o0 < o1 ? o1 : o0);
                                bkey.finish_hash();
                                if (auto bit = dom_tbl.find(bkey); bit != dom_tbl.end()) {
                                    folded = bit->second;
                                } else {
                                    inv_cmp_rewrites[i] = {nop, o0, o1};
                                    any_eliminated = true;
                                    if (rid < bound) {
                                        def_op[rid] = nop;
                                        def_a0[rid] = o0;
                                        def_a1[rid] = o1;
                                    }
                                    dom_tbl.emplace(bkey, rid);
                                    undo_stack.push_back({std::move(bkey), 0u});
                                    i += wc;
                                    continue;
                                }
                            } else if (rkind == TK_Float && rbits == 32 && cond < bound && t_val < bound &&
                                       def_op[cond] == OpFOrdLessThan && decos.cls[cond] == 0u &&
                                       def_op[t_val] == spv::OpFMul && init_deco_bits[t_val] <= 1u) {
                                // Portable f32 denormal flush `select(FAbs(x) < 2^-126, x * +0.0, x)`: result is
                                // guaranteed non-subnormal; elide completely when x is already known non-subnormal.
                                const uint32_t abs_id = resolve(def_a0[cond]);
                                const uint32_t thr_id = resolve(def_a1[cond]);
                                const uint32_t mul_a = resolve(def_a0[t_val]);
                                const uint32_t mul_b = resolve(def_a1[t_val]);
                                if (abs_id < bound && def_op[abs_id] == OpGlslFAbsSentinel && decos.cls[abs_id] == 0u &&
                                    resolve(def_a0[abs_id]) == f_val && thr_id < bound && is_f32_const[thr_id] &&
                                    f32_const_bits[thr_id] == 0x00800000u && mul_a == f_val && mul_b < bound &&
                                    is_f32_const[mul_b] && f32_const_bits[mul_b] == 0u) {
                                    if (rid < bound)
                                        f32_clean[rid] = 1;
                                    if (f_val < bound && f32_clean[f_val])
                                        folded = f_val;
                                }
                            }
                            if (!folded && sel_rewritten) {
                                w[3] = cond;
                                w[4] = t_val;
                                w[5] = f_val;
                                if (rid < bound) {
                                    def_a0[rid] = cond;
                                    def_a1[rid] = t_val;
                                    def_a2[rid] = f_val;
                                }
                            }
                        } else if (op == spv::OpCompositeExtract && wc == 5 && rkind == TK_Int && rbits == 32) {
                            const uint32_t src = resolve(w[3]);
                            const uint32_t idx = w[4];
                            if (idx <= 1 && src < bound &&
                                (def_op[src] == OpIAddCarry || def_op[src] == OpUMulExtended)) {
                                uint64_t xv = 0, yv = 0;
                                if (id_is_const(resolve(def_a0[src]), xv) && id_is_const(resolve(def_a1[src]), yv)) {
                                    const uint64_t r64 = def_op[src] == OpIAddCarry ? (xv + yv) : (xv * yv);
                                    folded = get_const(rty, uint32_t(r64 >> (32u * idx)));
                                }
                            }
                        } else if ((op == spv::OpUConvert || op == spv::OpLogicalNot || op == spv::OpNot) && wc == 4 &&
                                   (rkind == TK_Bool || rkind == TK_Int) &&
                                   (rbits == 1 || rbits == 32 || rbits == 64)) {
                            const uint32_t a = resolve(w[3]);
                            uint64_t av = 0;
                            if (id_is_const_fn(a, av)) {
                                const uint64_t res = op == spv::OpUConvert     ? av
                                                     : op == spv::OpLogicalNot ? uint64_t(!av)
                                                                               : ~av;
                                folded = get_const(rty, res);
                            } else if ((op == spv::OpLogicalNot || op == spv::OpNot) && a < bound && def_op[a] == op &&
                                       decos.cls[a] == 0u) {
                                const uint32_t inner = resolve(def_a0[a]);
                                if (inner < id_type.size() && id_type[inner] == rty)
                                    folded = inner;
                            } else if (op == spv::OpLogicalNot && a < bound && decos.cls[a] == 0u) {
                                if (const uint16_t inv = invert_icmp_op(def_op[a])) {
                                    uint32_t c0 = resolve(def_a0[a]), c1 = resolve(def_a1[a]);
                                    ExprKey ikey;
                                    ikey.op = inv;
                                    ikey.ty = rty;
                                    ikey.deco_cls = 0u;
                                    if (is_commutative_int_bool(inv) && c0 > c1) {
                                        ikey.add(c1);
                                        ikey.add(c0);
                                    } else {
                                        ikey.add(c0);
                                        ikey.add(c1);
                                    }
                                    ikey.finish_hash();
                                    if (auto iit = dom_tbl.find(ikey); iit != dom_tbl.end()) {
                                        folded = iit->second;
                                    } else if (init_use_cnt[a] == 1u) {
                                        inv_cmp_rewrites[i] = {inv, c0, c1};
                                        any_eliminated = true;
                                        if (rid < bound) {
                                            def_op[rid] = inv;
                                            def_a0[rid] = c0;
                                            def_a1[rid] = c1;
                                        }
                                        dom_tbl.emplace(ikey, rid);
                                        undo_stack.push_back({std::move(ikey), 0u});
                                        i += wc;
                                        continue;
                                    }
                                }
                            }
                        } else if (wc == 5 && (rkind == TK_Bool || rkind == TK_Int) &&
                                   (rbits == 1 || rbits == 32 || rbits == 64) &&
                                   (op == spv::OpIAdd || op == spv::OpISub || op == spv::OpIMul ||
                                    (op >= spv::OpLogicalEqual && op <= spv::OpLogicalAnd) ||
                                    (op >= spv::OpIEqual && op <= OpSLessThanEqual) ||
                                    (op >= spv::OpShiftRightLogical && op <= spv::OpBitwiseAnd))) {
                            const uint32_t a = resolve(w[3]), b = resolve(w[4]);
                            uint64_t xv = 0, yv = 0;
                            const bool ka = id_is_const_fn(a, xv), kb = id_is_const_fn(b, yv);
                            if (ka && kb) {
                                const uint32_t aty = a < id_type.size() ? id_type[a] : 0u;
                                const uint8_t abits = aty < bound ? ty_bits[aty] : 0;
                                if (abits == 1 || abits == 32 || abits == 64) {
                                    const uint64_t amsk = width_mask(abits);
                                    const uint64_t sgn = uint64_t(1) << (abits - 1u);
                                    bool ok = true;
                                    uint64_t rv = 0;
                                    switch (op) {
                                    case spv::OpIAdd:
                                        rv = xv + yv;
                                        break;
                                    case spv::OpISub:
                                        rv = xv - yv;
                                        break;
                                    case spv::OpIMul:
                                        rv = xv * yv;
                                        break;
                                    case spv::OpLogicalEqual:
                                    case spv::OpIEqual:
                                        rv = (xv == yv);
                                        break;
                                    case spv::OpLogicalNotEqual:
                                    case spv::OpINotEqual:
                                        rv = (xv != yv);
                                        break;
                                    case spv::OpLogicalOr:
                                    case spv::OpBitwiseOr:
                                        rv = xv | yv;
                                        break;
                                    case spv::OpLogicalAnd:
                                    case spv::OpBitwiseAnd:
                                        rv = xv & yv;
                                        break;
                                    case spv::OpBitwiseXor:
                                        rv = xv ^ yv;
                                        break;
                                    case spv::OpUGreaterThan:
                                        rv = (xv > yv);
                                        break;
                                    case spv::OpUGreaterThanEqual:
                                        rv = (xv >= yv);
                                        break;
                                    case spv::OpULessThan:
                                        rv = (xv < yv);
                                        break;
                                    case spv::OpULessThanEqual:
                                        rv = (xv <= yv);
                                        break;
                                    case OpSGreaterThan:
                                        rv = ((xv ^ sgn) > (yv ^ sgn));
                                        break;
                                    case OpSGreaterThanEqual:
                                        rv = ((xv ^ sgn) >= (yv ^ sgn));
                                        break;
                                    case OpSLessThan:
                                        rv = ((xv ^ sgn) < (yv ^ sgn));
                                        break;
                                    case OpSLessThanEqual:
                                        rv = ((xv ^ sgn) <= (yv ^ sgn));
                                        break;
                                    case spv::OpShiftRightLogical:
                                        if (yv >= abits)
                                            ok = false;
                                        else
                                            rv = xv >> yv;
                                        break;
                                    case spv::OpShiftRightArithmetic:
                                        if (yv >= abits)
                                            ok = false;
                                        else {
                                            rv = xv >> yv;
                                            if (yv && (xv & sgn))
                                                rv |= amsk ^ (amsk >> yv);
                                        }
                                        break;
                                    case spv::OpShiftLeftLogical:
                                        if (yv >= abits)
                                            ok = false;
                                        else
                                            rv = xv << yv;
                                        break;
                                    default:
                                        ok = false;
                                        break;
                                    }
                                    if (ok)
                                        folded = get_const(rty, rv);
                                }
                            } else {
                                const uint64_t rmsk = width_mask(rbits);
                                if ((op == spv::OpIAdd || op == spv::OpBitwiseOr || op == spv::OpBitwiseXor ||
                                     op == spv::OpLogicalOr) &&
                                    ((ka && xv == 0) || (kb && yv == 0))) {
                                    folded = ka ? b : a;
                                } else if ((op == spv::OpISub || op == spv::OpShiftRightLogical ||
                                            op == spv::OpShiftRightArithmetic || op == spv::OpShiftLeftLogical) &&
                                           kb && yv == 0) {
                                    folded = a;
                                } else if ((op == spv::OpIMul || op == spv::OpLogicalAnd || op == spv::OpBitwiseAnd) &&
                                           ((ka && xv == 0) || (kb && yv == 0))) {
                                    folded = get_const(rty, 0);
                                } else if ((op == spv::OpIMul || op == spv::OpLogicalAnd) &&
                                           ((ka && xv == 1) || (kb && yv == 1))) {
                                    folded = ka ? b : a;
                                } else if (op == spv::OpLogicalOr && ((ka && xv == 1) || (kb && yv == 1))) {
                                    folded = get_const(rty, 1);
                                } else if (op == spv::OpBitwiseAnd && ((ka && xv == rmsk) || (kb && yv == rmsk))) {
                                    folded = ka ? b : a;
                                } else if (op == spv::OpBitwiseOr && ((ka && xv == rmsk) || (kb && yv == rmsk))) {
                                    folded = get_const(rty, rmsk);
                                } else if (a == b) {
                                    if (op == spv::OpLogicalEqual || op == spv::OpIEqual ||
                                        op == spv::OpUGreaterThanEqual || op == OpSGreaterThanEqual ||
                                        op == spv::OpULessThanEqual || op == OpSLessThanEqual)
                                        folded = get_const(rty, 1);
                                    else if (op == spv::OpLogicalNotEqual || op == spv::OpINotEqual ||
                                             op == spv::OpUGreaterThan || op == OpSGreaterThan ||
                                             op == spv::OpULessThan || op == OpSLessThan || op == spv::OpISub ||
                                             op == spv::OpBitwiseXor)
                                        folded = get_const(rty, 0);
                                    else if (op == spv::OpBitwiseAnd || op == spv::OpBitwiseOr ||
                                             op == spv::OpLogicalAnd || op == spv::OpLogicalOr)
                                        folded = a;
                                } else if ((op == spv::OpLogicalAnd || op == spv::OpLogicalOr) && rkind == TK_Bool) {
                                    const uint16_t dual =
                                        (op == spv::OpLogicalAnd) ? spv::OpLogicalOr : spv::OpLogicalAnd;
                                    const uint64_t ann = (op == spv::OpLogicalAnd) ? 0ull : 1ull;
                                    uint32_t na = 0, nb_in = 0;
                                    if ((spv_is_lnot(a, na) && na == b) || (spv_is_lnot(b, nb_in) && nb_in == a)) {
                                        folded = get_const(rty, ann);
                                    } else if (a < bound && def_op[a] == dual && decos.cls[a] == 0u &&
                                               (resolve(def_a0[a]) == b || resolve(def_a1[a]) == b)) {
                                        folded = b;
                                    } else if (b < bound && def_op[b] == dual && decos.cls[b] == 0u &&
                                               (resolve(def_a0[b]) == a || resolve(def_a1[b]) == a)) {
                                        folded = a;
                                    } else if (a < bound && def_op[a] == op && decos.cls[a] == 0u) {
                                        const uint32_t x0 = resolve(def_a0[a]), x1 = resolve(def_a1[a]);
                                        uint32_t nx0 = 0, nx1 = 0;
                                        if (x0 == b || x1 == b)
                                            folded = a;
                                        else if ((spv_is_lnot(x0, nx0) && nx0 == b) ||
                                                 (spv_is_lnot(x1, nx1) && nx1 == b) ||
                                                 (spv_is_lnot(b, nb_in) && (nb_in == x0 || nb_in == x1)))
                                            folded = get_const(rty, ann);
                                    } else if (b < bound && def_op[b] == op && decos.cls[b] == 0u) {
                                        const uint32_t x0 = resolve(def_a0[b]), x1 = resolve(def_a1[b]);
                                        uint32_t nx0 = 0, nx1 = 0;
                                        if (x0 == a || x1 == a)
                                            folded = b;
                                        else if ((spv_is_lnot(x0, nx0) && nx0 == a) ||
                                                 (spv_is_lnot(x1, nx1) && nx1 == a) ||
                                                 (spv_is_lnot(a, na) && (na == x0 || na == x1)))
                                            folded = get_const(rty, ann);
                                    }
                                } else if (rkind == TK_Int && (rbits == 32 || rbits == 64) && (ka != kb)) {
                                    // Constant reassociation and shift/mask simplification on 32/64-bit integer ops.
                                    // Only rewrite in-place with a combined constant when `inner` has a single use
                                    // (`init_use_cnt[inner] == 1`) so we eliminate `inner` via DCE rather than
                                    // stretching `y`'s live range and creating new 64-bit constants along address
                                    // chains.
                                    const uint32_t inner = ka ? b : a;
                                    const uint64_t c1 = ka ? xv : yv;
                                    const bool single_use = inner < bound && init_use_cnt[inner] == 1u;
                                    auto rewrite_bin = [&](uint16_t new_op, uint32_t n0, uint32_t n1) {
                                        w[0] = (wc << 16) | new_op;
                                        w[3] = n0;
                                        w[4] = n1;
                                        op = new_op;
                                        if (rid < bound) {
                                            def_op[rid] = new_op;
                                            def_a0[rid] = n0;
                                            def_a1[rid] = n1;
                                        }
                                    };
                                    if (inner < bound && decos.cls[inner] == 0u && id_type[inner] == rty) {
                                        const uint16_t iop = def_op[inner];
                                        if (op == spv::OpIAdd) {
                                            if (iop == spv::OpIAdd) {
                                                const uint32_t p0 = resolve(def_a0[inner]), p1 = resolve(def_a1[inner]);
                                                uint64_t c2 = 0;
                                                uint32_t y = 0;
                                                if (id_is_const(p1, c2) && p0 < id_type.size() && id_type[p0] == rty)
                                                    y = p0;
                                                else if (id_is_const(p0, c2) && p1 < id_type.size() &&
                                                         id_type[p1] == rty)
                                                    y = p1;
                                                if (y) {
                                                    const uint64_t comb = (c1 + c2) & rmsk;
                                                    if (comb == 0)
                                                        folded = y;
                                                    else if (single_use) {
                                                        if (const uint32_t kc = get_const(rty, comb))
                                                            rewrite_bin(spv::OpIAdd, y, kc);
                                                    }
                                                }
                                            } else if (iop == spv::OpISub) {
                                                const uint32_t p0 = resolve(def_a0[inner]), p1 = resolve(def_a1[inner]);
                                                uint64_t c2 = 0;
                                                if (id_is_const(p1, c2) && p0 < id_type.size() && id_type[p0] == rty) {
                                                    const uint64_t comb = (c1 - c2) & rmsk;
                                                    if (comb == 0)
                                                        folded = p0;
                                                    else if (single_use) {
                                                        if (const uint32_t kc = get_const(rty, comb))
                                                            rewrite_bin(spv::OpIAdd, p0, kc);
                                                    }
                                                } else if (single_use && id_is_const(p0, c2) && p1 < id_type.size() &&
                                                           id_type[p1] == rty) {
                                                    if (const uint32_t kc = get_const(rty, (c2 + c1) & rmsk))
                                                        rewrite_bin(spv::OpISub, kc, p1);
                                                }
                                            }
                                        } else if (op == spv::OpISub && kb) {
                                            if (iop == spv::OpIAdd) {
                                                const uint32_t p0 = resolve(def_a0[inner]), p1 = resolve(def_a1[inner]);
                                                uint64_t c2 = 0;
                                                uint32_t y = 0;
                                                if (id_is_const(p1, c2) && p0 < id_type.size() && id_type[p0] == rty)
                                                    y = p0;
                                                else if (id_is_const(p0, c2) && p1 < id_type.size() &&
                                                         id_type[p1] == rty)
                                                    y = p1;
                                                if (y) {
                                                    const uint64_t comb = (c2 - c1) & rmsk;
                                                    if (comb == 0)
                                                        folded = y;
                                                    else if (single_use) {
                                                        if (const uint32_t kc = get_const(rty, comb))
                                                            rewrite_bin(spv::OpIAdd, y, kc);
                                                    }
                                                }
                                            } else if (iop == spv::OpISub) {
                                                const uint32_t p0 = resolve(def_a0[inner]), p1 = resolve(def_a1[inner]);
                                                uint64_t c2 = 0;
                                                if (id_is_const(p1, c2) && p0 < id_type.size() && id_type[p0] == rty) {
                                                    const uint64_t comb = (c2 + c1) & rmsk;
                                                    if (comb == 0)
                                                        folded = p0;
                                                    else if (single_use) {
                                                        if (const uint32_t kc = get_const(rty, comb))
                                                            rewrite_bin(spv::OpISub, p0, kc);
                                                    }
                                                }
                                            }
                                        } else if (op == spv::OpBitwiseAnd || op == spv::OpBitwiseOr ||
                                                   op == spv::OpBitwiseXor) {
                                            if (iop == op) {
                                                const uint32_t p0 = resolve(def_a0[inner]), p1 = resolve(def_a1[inner]);
                                                uint64_t c2 = 0;
                                                uint32_t y = 0;
                                                if (id_is_const(p1, c2) && p0 < id_type.size() && id_type[p0] == rty)
                                                    y = p0;
                                                else if (id_is_const(p0, c2) && p1 < id_type.size() &&
                                                         id_type[p1] == rty)
                                                    y = p1;
                                                if (y) {
                                                    if (op == spv::OpBitwiseAnd) {
                                                        const uint64_t comb = (c1 & c2) & rmsk;
                                                        if (comb == 0)
                                                            folded = get_const(rty, 0);
                                                        else if (comb == c2)
                                                            folded = inner;
                                                        else if (single_use) {
                                                            if (const uint32_t kc = get_const(rty, comb))
                                                                rewrite_bin(op, y, kc);
                                                        }
                                                    } else if (op == spv::OpBitwiseOr) {
                                                        const uint64_t comb = (c1 | c2) & rmsk;
                                                        if (comb == rmsk)
                                                            folded = get_const(rty, rmsk);
                                                        else if (comb == c2)
                                                            folded = inner;
                                                        else if (single_use) {
                                                            if (const uint32_t kc = get_const(rty, comb))
                                                                rewrite_bin(op, y, kc);
                                                        }
                                                    } else {
                                                        const uint64_t comb = (c1 ^ c2) & rmsk;
                                                        if (comb == 0)
                                                            folded = y;
                                                        else if (single_use) {
                                                            if (const uint32_t kc = get_const(rty, comb))
                                                                rewrite_bin(op, y, kc);
                                                        }
                                                    }
                                                }
                                            } else if (op == spv::OpBitwiseAnd && (iop == spv::OpShiftRightLogical ||
                                                                                   iop == spv::OpShiftLeftLogical)) {
                                                uint64_t s = 0;
                                                if (id_is_const(resolve(def_a1[inner]), s) && s < rbits) {
                                                    const uint64_t avail = (iop == spv::OpShiftRightLogical)
                                                                               ? (rmsk >> s)
                                                                               : ((rmsk << s) & rmsk);
                                                    if ((c1 & avail) == 0)
                                                        folded = get_const(rty, 0);
                                                    else if ((c1 & avail) == avail)
                                                        folded = inner;
                                                }
                                            } else if (op == spv::OpBitwiseAnd && iop == spv::OpBitwiseOr) {
                                                const uint32_t p0 = resolve(def_a0[inner]), p1 = resolve(def_a1[inner]);
                                                uint64_t c2 = 0;
                                                uint32_t y = 0;
                                                if (id_is_const(p1, c2) && p0 < id_type.size() && id_type[p0] == rty)
                                                    y = p0;
                                                else if (id_is_const(p0, c2) && p1 < id_type.size() &&
                                                         id_type[p1] == rty)
                                                    y = p1;
                                                if (y) {
                                                    if ((c2 & c1) == c1)
                                                        folded = get_const(rty, c1);
                                                    else if ((c2 & c1) == 0) {
                                                        if (const uint32_t kc = get_const(rty, c1))
                                                            rewrite_bin(spv::OpBitwiseAnd, y, kc);
                                                    }
                                                }
                                            }
                                        } else if ((op == spv::OpShiftRightLogical || op == spv::OpShiftLeftLogical) &&
                                                   kb && yv < rbits && iop == op) {
                                            const uint32_t y = resolve(def_a0[inner]);
                                            uint64_t s2 = 0;
                                            if (y < id_type.size() && id_type[y] == rty &&
                                                id_is_const(resolve(def_a1[inner]), s2) && s2 < rbits) {
                                                if (yv + s2 >= rbits) {
                                                    folded = get_const(rty, 0);
                                                } else if (single_use) {
                                                    const uint32_t sty = b < id_type.size() ? id_type[b] : 0u;
                                                    if (const uint32_t kc = get_const(sty, yv + s2))
                                                        rewrite_bin(op, y, kc);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        if (folded) {
                            rep[rid] = folded;
                            dead_word[i] = 1;
                            any_eliminated = true;
                            i += wc;
                            continue;
                        }
                    }

                    // Propagate non-subnormal f32 clean facts across the dominator tree (Rule 9: flush-known).
                    if (rid < bound && rty < bound && ty_kind[rty] == TK_Float && ty_bits[rty] == 32 &&
                        !f32_clean[rid]) {
                        if (op == OpConvertSToF || op == spv::OpConvertUToF) {
                            f32_clean[rid] = 1;
                        } else if (op == OpFConvert && wc == 4) {
                            const uint32_t a = resolve(w[3]);
                            const uint32_t aty = a < id_type.size() ? id_type[a] : 0u;
                            if (aty < bound && ty_kind[aty] == TK_Float && ty_bits[aty] == 16)
                                f32_clean[rid] = 1;
                        } else if (op == spv::OpFNegate && wc == 4) {
                            const uint32_t a = resolve(w[3]);
                            if (a < bound && f32_clean[a])
                                f32_clean[rid] = 1;
                        } else if (op == spv::OpExtInst && wc == 6 && glsl_ext_id != 0 && w[3] == glsl_ext_id &&
                                   w[4] == 4u) {
                            const uint32_t a = resolve(w[5]);
                            if (a < bound && f32_clean[a])
                                f32_clean[rid] = 1;
                        } else if (op == spv::OpSelect && wc == 6) {
                            const uint32_t a = resolve(w[4]), b = resolve(w[5]);
                            if (a < bound && b < bound && f32_clean[a] && f32_clean[b])
                                f32_clean[rid] = 1;
                        }
                    }

                    ExprKey key;
                    key.op = op;
                    key.ty = rty;
                    key.deco_cls = dcls;

                    if (op == spv::OpExtInst) {
                        key.add(resolve(w[3]));
                        key.add(w[4]); // ext_op literal
                        for (uint32_t k = 5; k < wc; k++)
                            key.add(resolve(w[k]));
                    } else if (op == spv::OpCompositeExtract) {
                        key.add(resolve(w[3]));
                        for (uint32_t k = 4; k < wc; k++)
                            key.add(w[k]); // literal indices
                    } else if (op == OpCompositeInsert || op == spv::OpVectorShuffle) {
                        key.add(resolve(w[3]));
                        key.add(resolve(w[4]));
                        for (uint32_t k = 5; k < wc; k++)
                            key.add(w[k]); // literal indices
                    } else if (wc == 5 && is_commutative_int_bool(op)) {
                        uint32_t a = resolve(w[3]), x = resolve(w[4]);
                        if (a > x)
                            std::swap(a, x);
                        key.add(a);
                        key.add(x);
                    } else {
                        for (uint32_t k = 3; k < wc; k++)
                            key.add(resolve(w[k]));
                    }
                    const bool zero_cost_local =
                        op == spv::OpConvertUToPtr ||
                        ((op == spv::OpAccessChain || op == OpInBoundsAccessChain) && rty < bound &&
                         ptr_type_sc[rty] == spv::PhysicalStorageBuffer) ||
                        op == spv::OpBitcast || op == spv::OpFNegate ||
                        (op == spv::OpExtInst && wc == 6 && glsl_ext_id != 0 && w[3] == glsl_ext_id && w[4] == 4u) ||
                        ((op == spv::OpUConvert || op == OpSConvert) && rty < bound && ty_bits[rty] == 64) ||
                        (op == spv::OpIAdd && wc == 5 && rty < bound && ty_bits[rty] == 64 &&
                         (is_const[resolve(w[3])] || is_const[resolve(w[4])]));
                    if (zero_cost_local) {
                        key.finish_hash();
                        auto [it, ins] = local_u2p.emplace(std::move(key), rid);
                        if (!ins) {
                            rep[rid] = it->second;
                            dead_word[i] = 1;
                            any_eliminated = true;
                        }
                    } else {
                        key.finish_hash();
                        auto [it, ins] = dom_tbl.emplace(key, rid);
                        if (!ins) {
                            rep[rid] = it->second;
                            dead_word[i] = 1;
                            any_eliminated = true;
                        } else {
                            undo_stack.push_back({std::move(key), 0u});
                        }
                    }
                } else if (op != spv::OpLabel && op != spv::OpPhi && op != spv::OpBranch &&
                           op != spv::OpBranchConditional && op != spv::OpSwitch && op != spv::OpSelectionMerge &&
                           op != spv::OpLoopMerge && op != spv::OpReturn && op != spv::OpReturnValue &&
                           op != spv::OpUnreachable && op != spv::OpVariable) {
                    // Conservative barrier for any other side-effecting / memory-reading instruction (e.g.,
                    // OpAtomicLoad, OpCopyMemory, vendor/ext memory ops).
                    for_each_id_operand(op, wc, [&](uint32_t k) {
                        const uint32_t arg = resolve(w[k]);
                        if (arg < bound && root_var[arg]) {
                            last_unread_store.erase(root_var[arg]);
                            if (op == 63u /*OpCopyMemory*/)
                                invalidate_var(root_var[arg]);
                        } else {
                            const uint32_t asc = ptr_storage_class(arg);
                            if (asc == spv::Private) {
                                erase_unread_sc(spv::Private);
                                if (op == 63u)
                                    invalidate_all_priv();
                            } else if (asc == spv::Function) {
                                erase_unread_sc(spv::Function);
                                if (op == 63u)
                                    invalidate_all_func();
                            }
                        }
                    });
                }

                i += wc;
            }
        };

        struct Frame {
            uint32_t b;
            size_t next_kid;
            size_t undo_mark;
            size_t kb_mark;
        };
        std::vector<Frame> st;
        st.reserve(nb);
        {
            const size_t mark0 = undo_stack.size();
            const size_t kbm0 = kb_undo.size();
            process_block(0);
            st.push_back({0u, 0u, mark0, kbm0});
        }
        while (!st.empty()) {
            Frame& f = st.back();
            if (f.next_kid < dom_kids[f.b].size()) {
                const uint32_t child = dom_kids[f.b][f.next_kid++];
                const size_t mark = undo_stack.size();
                const size_t kbm = kb_undo.size();
                if (pred[child].size() == 1 && pred[child][0] == f.b && blk_br_cond5[f.b] &&
                    blk_br_t5[f.b] != blk_br_f5[f.b]) {
                    if (int32_t(child) == blk_br_t5[f.b])
                        assert_bool(assert_bool, blk_br_cond5[f.b], 1, 0);
                    else if (int32_t(child) == blk_br_f5[f.b])
                        assert_bool(assert_bool, blk_br_cond5[f.b], 0, 0);
                }
                process_block(child);
                st.push_back({child, 0u, mark, kbm});
            } else {
                while (kb_undo.size() > f.kb_mark) {
                    const auto [id, prev] = kb_undo.back();
                    known_bool[id] = prev;
                    kb_undo.pop_back();
                }
                while (undo_stack.size() > f.undo_mark) {
                    const UndoEntry& u = undo_stack.back();
                    if (u.prev_val == 0)
                        dom_tbl.erase(u.key);
                    else
                        dom_tbl[u.key] = u.prev_val;
                    undo_stack.pop_back();
                }
                st.pop_back();
            }
        }

        // Clear blk_of entries for this function's labels.
        for (uint32_t lbl : fn_labels)
            blk_of[lbl] = -1;
    }

    // 6. Rebuild m.code: drop eliminated instructions and rewrite all ID operands.
    if (any_eliminated) {
        std::vector<uint32_t> new_code;
        new_code.reserve(m.code.size());
        for (size_t i = 0; i < m.code.size();) {
            const uint32_t wc = m.code[i] >> 16;
            const uint16_t op = uint16_t(m.code[i] & 0xffff);
            if (!wc || i + wc > m.code.size())
                break;
            if (!dead_word[i]) {
                if (auto rit = inv_cmp_rewrites.find(i); rit != inv_cmp_rewrites.end()) {
                    const uint32_t a0 = resolve(rit->second.a0), a1 = resolve(rit->second.a1);
                    spv::Module::put(new_code, rit->second.op, {m.code[i + 1], m.code[i + 2], a0, a1});
                } else {
                    const size_t dst = new_code.size();
                    new_code.insert(new_code.end(), m.code.begin() + ptrdiff_t(i), m.code.begin() + ptrdiff_t(i + wc));
                    for_each_id_operand(op, wc, [&](uint32_t k) {
                        const uint32_t id = new_code[dst + k];
                        if (id < bound && rep[id])
                            new_code[dst + k] = resolve(id);
                    });
                }
            }
            i += wc;
        }
        m.code = std::move(new_code);

        if (!m.annots.empty()) {
            std::vector<uint32_t> kept;
            kept.reserve(m.annots.size());
            for (size_t i = 0; i < m.annots.size();) {
                const uint32_t wc = m.annots[i] >> 16, op = m.annots[i] & 0xffff;
                if (!wc || i + wc > m.annots.size())
                    break;
                const bool drop = (op == spv::OpDecorate && wc >= 3 && m.annots[i + 1] < bound && rep[m.annots[i + 1]]);
                if (!drop)
                    kept.insert(kept.end(), m.annots.begin() + ptrdiff_t(i), m.annots.begin() + ptrdiff_t(i + wc));
                i += wc;
            }
            m.annots = std::move(kept);
        }
        if (!m.debug.empty()) {
            std::vector<uint32_t> kept;
            kept.reserve(m.debug.size());
            for (size_t i = 0; i < m.debug.size();) {
                const uint32_t wc = m.debug[i] >> 16, op = m.debug[i] & 0xffff;
                if (!wc || i + wc > m.debug.size())
                    break;
                const bool drop = (op == spv::OpName && wc >= 3 && m.debug[i + 1] < bound && rep[m.debug[i + 1]]);
                if (!drop)
                    kept.insert(kept.end(), m.debug.begin() + ptrdiff_t(i), m.debug.begin() + ptrdiff_t(i + wc));
                i += wc;
            }
            m.debug = std::move(kept);
        }
    }

    GvnModuleInfo info{
        glsl_ext_id, bound,        m.bound,  false,     pure_helper_fn, ptr_pointee,    int_ty_words, ty_kind,
        ty_bits,     id_type,      is_const, const_val, is_f32_const,   f32_const_bits, root_var,     root_sc,
        var_ptr_ty,  var_volatile, {},
    };
    info.rebuild_deco_bits(m);

    // 7. Pruned-SSA Function-slot promotion to OpPhi (and write-only Function-slot removal).
    gvn_promote_function_slots(m, info);

    // 7a. Disjoint-region Function-variable slot coloring for surviving slots.
    gvn_color_function_slots(m, info);

    // 7a2. State-refined SSA live-range kill fences (pre-7b).
    if (cfg.state_kill_fences)
        gvn_insert_state_kill_fences(m, info);

    // 7b. Post-mem2reg OpPhi simplification and complementary OpUndef-Phi coalescing.
    gvn_simplify_phis(m, info);

    // 7c. Quad/subgroup-uniform convergent op GVN and dead-branch pruning.
    gvn_fold_convergent_uniform_ops(m, info);

    // 8, 8a, 8b. Linear basic-block fusion, backward observed-condition OpSelect elimination, and f32 flush sharing.
    gvn_fuse_blocks_and_simplify_selects(m, info);

    // 8c. Hoist pure warp-uniform instructions out of small divergent OpSelectionMerge arms.
    hoist_divergent_uniform_ops(m, HoistCtx{
                                       glsl_ext_id,
                                       bound,
                                       is_const,
                                       const_val,
                                       id_type,
                                       int_ty_words,
                                       root_var,
                                       root_sc,
                                       var_volatile,
                                       var_written,
                                       var_set,
                                       var_binding,
                                   });

    // 8d. Shorten live ranges across loops: pressure-strict post-loop sinking + cheap-op rematerialization near uses.
    if (cfg.shorten_live_ranges)
        shorten_loop_live_ranges(m, glsl_ext_id, var_volatile, var_written, cfg);

    // 8e. Uniform-predicate (UP0..UP6) pressure relief: rematerialize bit-test bools and pack excess
    // long-lived subgroup-uniform bools into u32 bitmasks.
    if (cfg.pack_uniform_bools)
        pack_and_remat_uniform_bools(m, info);

    // 9. Backward pure-instruction DCE over m.code, plus reverse pruning of unused constants in m.globals.
    const std::vector<uint32_t> empty_saved;
    gvn_dce_module(m, info, empty_saved);
}

} // namespace xlat::ir
