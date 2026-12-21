// A shader override's own statement of what it needs and declares (override_inspect.h).
#include "override_inspect.h"

#include "shell_vertex.h" // describe_elements, distances
#include "slot_map.h"

#include "../emit.h" // location_of, sig_element
#include "../spirv.h"

#include <xlat/native_buffer_abi.h>

#include <algorithm>
#include <cstring>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace xlat::ir {

namespace {

// Numbers spirv.h does not name (SPIR-V Unified Specification).
constexpr uint32_t kOpTypeMatrix = 24, kOpTypeForwardPointer = 39, kOpCopyMemory = 63, kOpCopyMemorySized = 64;
constexpr uint32_t kOpFunction = 54, kOpAtomicFlagTestAndSet = 318, kOpAtomicFlagClear = 319;
constexpr uint32_t kOpCooperativeMatrixStoreKHR = 4458, kOpAtomicFMinEXT = 5614, kOpAtomicFMaxEXT = 5615,
                   kOpAtomicFAddEXT = 6035;
constexpr uint32_t kStorageInput = 1, kStorageOutput = 3, kStorageWorkgroup = 4, kStorageImage = 11,
                   kStoragePhysicalStorageBuffer = 5349;
constexpr uint32_t kModeOutputVertices = 26, kModeSubgroupSize = 35, kModeLocalSizeId = 38,
                   kModeOutputPrimitivesEXT = 5270;
constexpr uint32_t kDecRowMajor = 4, kDecArrayStride = 6, kDecMatrixStride = 7;
constexpr uint32_t kCapFloat16 = 9, kCapFloat64 = 10, kCapGroupNonUniformClustered = 67,
                   kCapUniformAndStorageBuffer16BitAccess = 4434, kCapUniformAndStorageBuffer8BitAccess = 4449,
                   kCapRayQueryKHR = 4472, kCapMeshShadingEXT = 5283, kCapComputeDerivativeGroupQuadsKHR = 5288,
                   kCapFragmentShaderPixelInterlockEXT = 5378, kCapRayQueryPositionFetchKHR = 5391;

// The Extension bit an OpExtension names (one Vulkan extension of translation.cpp's table each).
uint32_t extension_bit(std::string_view name) {
    static constexpr std::pair<std::string_view, uint32_t> kNames[] = {
        {"SPV_KHR_quad_control", ext_quad_control},
        {"SPV_KHR_maximal_reconvergence", ext_maximal_reconvergence},
        {"SPV_KHR_fragment_shader_barycentric", ext_barycentric},
        {"SPV_NV_fragment_shader_barycentric", ext_barycentric},
        {"SPV_EXT_mesh_shader", ext_mesh_shader},
        {"SPV_EXT_fragment_shader_interlock", ext_interlock},
        {"SPV_KHR_fma", ext_shader_fma},
        {"SPV_KHR_subgroup_uniform_control_flow", ext_subgroup_uniform_control_flow},
        {"SPV_EXT_shader_image_int64", ext_image_int64_atomics},
        {"SPV_KHR_ray_query", ext_ray_query},
        {"SPV_KHR_ray_tracing_position_fetch", ext_ray_tracing_position_fetch},
        {"SPV_KHR_compute_shader_derivatives", ext_compute_shader_derivatives},
        {"SPV_NV_compute_shader_derivatives", ext_compute_shader_derivatives},
    };
    for (const auto& [n, bit] : kNames)
        if (n == name)
            return bit;
    return 0;
}

// What a capability needs of the device: Extension bits and Feature bits (as the emitters require them beside the
// capability: spv_emit_ctx.cpp, spv_mem_native.cpp, spv_image.h, spv_rayquery.cpp, the shells).
void capability_bits(uint32_t cap, OverrideSpirvFacts& f) {
    switch (cap) {
    case spv::CapInt64:
    case spv::CapInt64Atomics:
        f.features |= feat_int64;
        break;
    case spv::CapInt16:
        f.features |= feat_int16;
        break;
    case kCapFloat16:
        f.features |= feat_float16;
        break;
    case kCapFloat64:
        f.features |= feat_float64;
        break;
    case spv::CapInt8:
        f.features |= feat_int8;
        break;
    case spv::CapClipDistance:
    case spv::CapCullDistance:
        f.features |= feat_clip_distance;
        break;
    case spv::CapPhysicalStorageBufferAddresses:
        f.features |= feat_buffer_device_address;
        break;
    case spv::CapRuntimeDescriptorArray:
        f.features |= feat_runtime_descriptor_array;
        break;
    case spv::CapStorageBuffer8BitAccess:
    case kCapUniformAndStorageBuffer8BitAccess:
        f.features |= feat_storage_buffer_8bit;
        break;
    case spv::CapStorageBuffer16BitAccess:
    case kCapUniformAndStorageBuffer16BitAccess:
        f.features |= feat_storage_buffer_16bit;
        break;
    case spv::CapStorageBufferArrayNonUniformIndexing:
        f.features |= feat_storage_buffer_nonuniform;
        break;
    case spv::CapUniformTexelBufferArrayDynamicIndexing:
        f.features |= feat_uniform_texel_dynamic;
        break;
    case spv::CapUniformTexelBufferArrayNonUniformIndexing:
        f.features |= feat_uniform_texel_nonuniform;
        break;
    case spv::CapStorageTexelBufferArrayDynamicIndexing:
        f.features |= feat_storage_texel_dynamic;
        break;
    case spv::CapStorageTexelBufferArrayNonUniformIndexing:
        f.features |= feat_storage_texel_nonuniform;
        break;
    case spv::CapQuadControlKHR:
        f.extensions |= ext_quad_control;
        break;
    case spv::CapFragmentBarycentricKHR:
        f.extensions |= ext_barycentric;
        break;
    case kCapMeshShadingEXT:
        f.extensions |= ext_mesh_shader;
        break;
    case kCapFragmentShaderPixelInterlockEXT:
        f.extensions |= ext_interlock;
        break;
    case spv::CapFMAKHR:
        f.extensions |= ext_shader_fma;
        break;
    case spv::CapInt64ImageEXT:
        f.extensions |= ext_image_int64_atomics;
        break;
    case kCapRayQueryKHR:
        f.extensions |= ext_ray_query;
        break;
    case kCapRayQueryPositionFetchKHR:
        f.extensions |= ext_ray_tracing_position_fetch;
        break;
    case spv::CapComputeDerivativeGroupLinearKHR:
    case kCapComputeDerivativeGroupQuadsKHR:
        f.extensions |= ext_compute_shader_derivatives;
        break;
    case spv::CapGroupNonUniform:
    case spv::CapGroupNonUniformVote:
    case spv::CapGroupNonUniformArithmetic:
    case spv::CapGroupNonUniformBallot:
    case spv::CapGroupNonUniformShuffle:
    case spv::CapGroupNonUniformShuffleRelative:
    case kCapGroupNonUniformClustered:
    case spv::CapGroupNonUniformQuad:
    case spv::CapGroupNonUniformPartitionedNV:
    case spv::CapGroupNonUniformRotateKHR:
        f.group_non_uniform = true;
        break;
    default:
        break;
    }
}

bool is_annotation_or_debug(uint32_t op) {
    return op == 5 /* OpName */ || op == 6 /* OpMemberName */ || op == spv::OpDecorate || op == spv::OpMemberDecorate ||
           op == 332 /* OpDecorateId */ || op == 5632 /* OpDecorateString */ || op == 5633 /* OpMemberDecorateString */;
}

// An instruction that writes through its pointer operand: the operand's word index, or 0.
uint32_t written_pointer_operand(uint32_t op) {
    switch (op) {
    case spv::OpStore:
    case spv::OpAtomicStore:
    case kOpCopyMemory:
    case kOpCopyMemorySized:
    case kOpAtomicFlagClear:
    case kOpCooperativeMatrixStoreKHR:
        return 1;
    case spv::OpAtomicExchange:
    case spv::OpAtomicCompareExchange:
    case 231: // OpAtomicCompareExchangeWeak
    case 232: // OpAtomicIIncrement
    case 233: // OpAtomicIDecrement
    case spv::OpAtomicIAdd:
    case spv::OpAtomicISub:
    case spv::OpAtomicSMin:
    case spv::OpAtomicUMin:
    case spv::OpAtomicSMax:
    case spv::OpAtomicUMax:
    case spv::OpAtomicAnd:
    case spv::OpAtomicOr:
    case spv::OpAtomicXor:
    case kOpAtomicFlagTestAndSet:
    case kOpAtomicFMinEXT:
    case kOpAtomicFMaxEXT:
    case kOpAtomicFAddEXT:
        return 3;
    default:
        return 0;
    }
}

struct Scan {
    std::span<const uint32_t> w;
    std::unordered_map<uint32_t, size_t> def; // a type's or constant's id -> its instruction's first word
    std::unordered_map<uint64_t, uint32_t> member_offset;
    std::unordered_map<uint64_t, uint32_t> member_matrix_stride;
    std::unordered_set<uint64_t> member_row_major;
    std::unordered_map<uint32_t, uint32_t> array_stride;
    std::string why;

    const uint32_t* at(uint32_t id) const {
        const auto it = def.find(id);
        return it == def.end() ? nullptr : &w[it->second];
    }

    // Bytes of a type in Workgroup storage (explicit Offsets respected); false for an unsized type.
    bool size_of(uint32_t id, uint64_t& out, int depth = 0) {
        const uint32_t* a = at(id);
        if (!a || depth > 32)
            return why = "a Workgroup type without a size", false;
        const uint32_t op = a[0] & 0xffffu, wc = a[0] >> 16;
        switch (op) {
        case spv::OpTypeBool:
            out = 4;
            return true;
        case spv::OpTypeInt:
        case spv::OpTypeFloat:
            out = wc >= 3 ? (a[2] + 7) / 8 : 0;
            return out != 0 || (why = "a Workgroup scalar without a width", false);
        case spv::OpTypeVector:
        case kOpTypeMatrix: {
            uint64_t e = 0;
            if (wc < 4 || !size_of(a[2], e, depth + 1))
                return false;
            out = e * a[3];
            return true;
        }
        case spv::OpTypeArray: {
            const uint32_t* n = wc >= 4 ? at(a[3]) : nullptr;
            uint64_t e = 0;
            if (!n || (n[0] & 0xffffu) != spv::OpConstant || (n[0] >> 16) < 4)
                return why = "a Workgroup array whose length is not a constant", false;
            if (!size_of(a[2], e, depth + 1))
                return false;
            if (const auto it = array_stride.find(id); it != array_stride.end())
                e = std::max<uint64_t>(e, it->second);
            out = e * n[3];
            return true;
        }
        case spv::OpTypeStruct: {
            uint64_t end = 0, next = 0;
            for (uint32_t m = 0; m + 2 < wc; m++) {
                uint64_t s = 0;
                const uint32_t mtype = a[2 + m];
                if (!size_of(mtype, s, depth + 1))
                    return false;
                if (const auto ms = member_matrix_stride.find(uint64_t(id) << 32 | m);
                    ms != member_matrix_stride.end()) {
                    const uint32_t* mt = at(mtype);
                    const uint32_t* col =
                        (mt && (mt[0] & 0xffffu) == kOpTypeMatrix && (mt[0] >> 16) >= 4) ? at(mt[2]) : nullptr;
                    uint64_t elem_bytes = 0;
                    if (!col || (col[0] & 0xffffu) != spv::OpTypeVector || (col[0] >> 16) < 4 ||
                        !size_of(col[2], elem_bytes, depth + 2))
                        return why = "a Workgroup MatrixStride member with an unsupported matrix type", false;
                    const bool row_major = member_row_major.count(uint64_t(id) << 32 | m) != 0;
                    const uint64_t majors = row_major ? col[3] : mt[3];
                    const uint64_t minors = row_major ? mt[3] : col[3];
                    if (majors > 0)
                        s = std::max<uint64_t>(s, uint64_t(ms->second) * (majors - 1) + elem_bytes * minors);
                }
                const auto off = member_offset.find(uint64_t(id) << 32 | m);
                const uint64_t o = off == member_offset.end() ? next : off->second;
                next = o + s;
                end = std::max(end, next);
            }
            out = end;
            return true;
        }
        default:
            return why = "a Workgroup type without a size", false;
        }
    }

    // The type a pointer type points to (0: untyped or unknown).
    uint32_t pointee(uint32_t ptr_type) const {
        const uint32_t* a = at(ptr_type);
        return a && (a[0] & 0xffffu) == spv::OpTypePointer && (a[0] >> 16) >= 4 ? a[3] : 0;
    }
    // Arrays stripped (per-vertex and per-invocation arrays of the stage interface).
    uint32_t strip_arrays(uint32_t t) const {
        for (int k = 0; k < 8; k++) {
            const uint32_t* a = at(t);
            if (!a || (a[0] >> 16) < 3 ||
                ((a[0] & 0xffffu) != spv::OpTypeArray && (a[0] & 0xffffu) != spv::OpTypeRuntimeArray))
                break;
            t = a[2];
        }
        return t;
    }
    // Components of an interface scalar or vector type.
    uint32_t components(uint32_t t) const {
        const uint32_t* a = at(t);
        return a && (a[0] & 0xffffu) == spv::OpTypeVector && (a[0] >> 16) >= 4 ? a[3] : 1u;
    }
};

} // namespace

bool scan_override_spirv(std::span<const uint32_t> words, OverrideSpirvFacts& f, std::string& why) {
    f = {};
    if (words.size() < 5 || words[0] != 0x07230203u)
        return why = "not a SPIR-V module", false;
    Scan s{words, {}, {}, {}, {}, {}, {}};
    std::unordered_map<uint32_t, uint32_t> location, component, index, builtin, dset, binding;
    std::unordered_map<uint32_t, uint32_t> member_builtins; // struct -> bit per Position / ClipDistance / CullDistance
    std::unordered_set<uint32_t> blocks, psb_types, psb_values, int64_types, non_image_i64_ptr_types,
        non_image_i64_ptr_values;
    struct Var {
        uint32_t id, type, sc; // `type`: the pointer type (OpVariable) or the data type (OpUntypedVariableKHR)
        bool untyped;
    };
    std::vector<Var> vars;
    std::vector<uint32_t> written, atomic_ptrs;
    bool explicit_workgroup_layout = false, has_int64_atomics = false, has_int64_image = false, in_functions = false;
    for (size_t i = 5; i < words.size();) {
        const uint32_t wc = words[i] >> 16, op = words[i] & 0xffffu;
        if (!wc || wc > words.size() - i)
            return why = "a malformed instruction stream", false;
        const uint32_t* a = &words[i];
        switch (op) {
        case spv::OpCapability:
            if (wc >= 2) {
                capability_bits(a[1], f);
                explicit_workgroup_layout |= a[1] == spv::CapWorkgroupMemoryExplicitLayoutKHR;
                has_int64_atomics |= a[1] == spv::CapInt64Atomics;
                has_int64_image |= a[1] == spv::CapInt64ImageEXT;
            }
            break;
        case spv::OpExtension:
            if (wc >= 2) {
                const char* str = reinterpret_cast<const char*>(a + 1);
                f.extensions |= extension_bit(std::string_view(str, strnlen(str, (wc - 1) * 4)));
            }
            break;
        case spv::OpEntryPoint:
            if (wc < 4)
                return why = "a malformed OpEntryPoint", false;
            {
                const char* name = reinterpret_cast<const char*>(a + 3);
                const size_t max_len = size_t(wc - 3) * 4;
                const size_t len = strnlen(name, max_len);
                if (len == max_len || std::string_view(name, len) != "main")
                    return why = "entry point is not \"main\"", false;
            }
            f.entry_points++;
            f.model = a[1];
            break;
        case spv::OpExecutionMode:
            if (wc >= 3) {
                if (a[2] == spv::ModeLocalSize && wc >= 6) {
                    f.local_size = true;
                    f.local[0] = a[3], f.local[1] = a[4], f.local[2] = a[5];
                } else if (a[2] == kModeOutputVertices && wc >= 4) {
                    f.output_vertices = a[3];
                } else if (a[2] == kModeOutputPrimitivesEXT && wc >= 4) {
                    f.output_primitives = a[3];
                } else if (a[2] == kModeSubgroupSize && wc >= 4) {
                    f.subgroup_size_mode = a[3];
                } else if (a[2] == spv::ModeSubgroupUniformControlFlowKHR) {
                    f.uniform_control_flow = true;
                }
            }
            break;
        case spv::OpExecutionModeId:
            if (wc >= 3 && a[2] == kModeLocalSizeId)
                return why = "a LocalSizeId workgroup", false;
            break;
        case spv::OpDecorate:
            if (wc >= 3) {
                const uint32_t v = wc >= 4 ? a[3] : 0;
                switch (a[2]) {
                case spv::DecLocation:
                    location[a[1]] = v;
                    break;
                case spv::DecComponent:
                    component[a[1]] = v;
                    break;
                case spv::DecIndex:
                    index[a[1]] = v;
                    break;
                case spv::DecBuiltIn:
                    builtin[a[1]] = v;
                    break;
                case spv::DecDescriptorSet:
                    dset[a[1]] = v;
                    break;
                case spv::DecBinding:
                    binding[a[1]] = v;
                    break;
                case spv::DecBlock:
                    blocks.insert(a[1]);
                    break;
                case kDecArrayStride:
                    if (wc >= 4)
                        s.array_stride[a[1]] = v;
                    break;
                default:
                    break;
                }
            }
            break;
        case spv::OpMemberDecorate:
            if (wc >= 5 && a[3] == spv::DecBuiltIn && a[4] <= spv::BuiltInCullDistance)
                member_builtins[a[1]] |= 1u << a[4];
            else if (wc >= 5 && a[3] == spv::DecOffset)
                s.member_offset[uint64_t(a[1]) << 32 | a[2]] = a[4];
            else if (wc >= 5 && a[3] == kDecMatrixStride)
                s.member_matrix_stride[uint64_t(a[1]) << 32 | a[2]] = a[4];
            else if (wc >= 4 && a[3] == kDecRowMajor)
                s.member_row_major.insert(uint64_t(a[1]) << 32 | a[2]);
            break;
        case spv::OpTypeBool:
        case spv::OpTypeStruct:
            if (wc < 2)
                return why = "a malformed type instruction", false;
            s.def[a[1]] = i;
            break;
        case spv::OpTypeInt:
            if (wc < 4)
                return why = "a malformed OpTypeInt instruction", false;
            s.def[a[1]] = i;
            if (a[2] == 64)
                int64_types.insert(a[1]);
            break;
        case spv::OpTypeFloat:
        case spv::OpTypeRuntimeArray:
            if (wc < 3)
                return why = "a malformed type instruction", false;
            s.def[a[1]] = i;
            break;
        case spv::OpTypeVector:
        case kOpTypeMatrix:
        case spv::OpTypeArray:
            if (wc < 4)
                return why = "a malformed type instruction", false;
            s.def[a[1]] = i;
            break;
        case spv::OpTypePointer:
            if (wc < 4)
                return why = "a malformed OpTypePointer instruction", false;
            s.def[a[1]] = i;
            if (a[2] == kStoragePhysicalStorageBuffer)
                psb_types.insert(a[1]);
            if (a[2] != kStorageImage && int64_types.count(a[3]))
                non_image_i64_ptr_types.insert(a[1]);
            break;
        case spv::OpTypeUntypedPointerKHR:
            if (wc < 3)
                return why = "a malformed OpTypeUntypedPointerKHR instruction", false;
            s.def[a[1]] = i;
            if (a[2] == kStoragePhysicalStorageBuffer)
                psb_types.insert(a[1]);
            break;
        case kOpTypeForwardPointer:
            if (wc < 3)
                return why = "a malformed OpTypeForwardPointer instruction", false;
            if (a[2] == kStoragePhysicalStorageBuffer)
                psb_types.insert(a[1]);
            break;
        case spv::OpConstant:
            if (wc < 4)
                return why = "a malformed OpConstant instruction", false;
            s.def[a[2]] = i;
            break;
        case spv::OpVariable:
            if (wc < 4)
                return why = "a malformed OpVariable instruction", false;
            vars.push_back({a[2], a[1], a[3], false});
            break;
        case spv::OpUntypedVariableKHR:
            if (wc < 4)
                return why = "a malformed OpUntypedVariableKHR instruction", false;
            vars.push_back({a[2], wc >= 5 ? a[4] : 0u, a[3], true});
            break;
        case kOpFunction:
            in_functions = true;
            break;
        default:
            break;
        }
        // A value of a PhysicalStorageBuffer pointer type: every instruction of a function body whose first operand
        // is such a type is one producing such a value (its result type), whatever its opcode.
        if (in_functions && wc >= 3 && !is_annotation_or_debug(op)) {
            if (psb_types.count(a[1]))
                psb_values.insert(a[2]);
            if (non_image_i64_ptr_types.count(a[1]))
                non_image_i64_ptr_values.insert(a[2]);
        }
        if (const uint32_t k = written_pointer_operand(op); k && wc > k)
            written.push_back(a[k]);
        if ((op >= 227u && op <= 242u) || op == kOpAtomicFlagTestAndSet || op == kOpAtomicFlagClear ||
            op == kOpAtomicFMinEXT || op == kOpAtomicFMaxEXT || op == kOpAtomicFAddEXT) {
            const uint32_t pk = (op == spv::OpAtomicStore || op == kOpAtomicFlagClear) ? 1u : 3u;
            if (wc > pk)
                atomic_ptrs.push_back(a[pk]);
        }
        i += wc;
    }
    if (has_int64_atomics && !has_int64_image)
        return why = "Int64Atomics requires unsupported buffer/workgroup 64-bit atomics", false;
    for (const Var& v : vars)
        if (!v.untyped && non_image_i64_ptr_types.count(v.type))
            non_image_i64_ptr_values.insert(v.id);
    for (uint32_t p : atomic_ptrs)
        if (non_image_i64_ptr_values.count(p))
            return why =
                       "non-image 64-bit atomic requires unsupported shaderBufferInt64Atomics/shaderSharedInt64Atomics",
                   false;
    for (uint32_t p : written)
        if (psb_values.count(p)) {
            f.psb_store = true;
            break;
        }

    uint64_t wg_plain = 0, wg_block = 0;
    for (const Var& v : vars) {
        const uint32_t type = v.untyped ? v.type : s.pointee(v.type);
        if (v.sc == kStorageWorkgroup) {
            uint64_t bytes = 0;
            if (!type || !s.size_of(type, bytes))
                return why = s.why.empty() ? "a Workgroup variable without a type" : s.why, false;
            if (explicit_workgroup_layout && blocks.count(type))
                wg_block = std::max(wg_block, bytes); // explicitly laid out Workgroup blocks alias one another
            else
                wg_plain += bytes;
            continue;
        }
        if (const auto ds = dset.find(v.id); ds != dset.end() && ds->second == native_buf::kNativeBufferSet) {
            // spv_mem_native.cpp: the native texel and storage buffer arrays need robust access and null descriptors;
            // the promoted CBV uniform and storage buffers need robust access.
            const auto b = binding.find(v.id);
            const uint32_t bind = b == binding.end() ? ~0u : b->second;
            if (bind == native_buf::kNativeStorageBufferBinding ||
                bind == native_buf::kNativeUniformTexelBufferBinding ||
                bind == native_buf::kNativeStorageTexelBufferBinding)
                f.features |= feat_robust_buffer_access2 | feat_null_descriptor;
            else if (bind >= native_buf::kCbvUboBaseBinding && bind != ~0u)
                f.features |= feat_robust_buffer_access2;
        }
        if (v.sc != kStorageInput && v.sc != kStorageOutput)
            continue;
        uint32_t built_in_bits = 0;
        if (const auto bi = builtin.find(v.id); bi != builtin.end())
            built_in_bits = bi->second <= spv::BuiltInCullDistance ? 1u << bi->second : 0x80000000u;
        const uint32_t base = s.strip_arrays(type);
        if (const auto mb = member_builtins.find(base); mb != member_builtins.end())
            built_in_bits |= mb->second;
        if (built_in_bits || builtin.count(v.id)) {
            if (v.sc == kStorageOutput) {
                f.out_position |= (built_in_bits >> spv::BuiltInPosition & 1) != 0;
                f.out_clip |= (built_in_bits >> spv::BuiltInClipDistance & 1) != 0;
                f.out_cull |= (built_in_bits >> spv::BuiltInCullDistance & 1) != 0;
            }
            continue;
        }
        const auto loc = location.find(v.id);
        if (loc == location.end())
            continue;
        if (loc->second >= 64)
            return why = "a Location past 63", false;
        if (v.sc == kStorageInput) {
            f.in_locations |= 1ull << loc->second;
            const auto c = component.find(v.id);
            const uint32_t c0 = c == component.end() ? 0u : c->second;
            for (uint32_t k = c0; k < c0 + s.components(base) && k < 4; k++)
                f.in_words.add(loc->second, k);
        } else {
            f.out_locations |= 1ull << loc->second;
            const auto ix = index.find(v.id);
            const uint32_t target = ix == index.end() ? loc->second : ix->second;
            if (target < 64)
                f.out_targets |= 1ull << target;
        }
    }
    const uint64_t wg = wg_plain + wg_block;
    if (wg > 0xffffffffull)
        return why = "more Workgroup storage than 4 GiB", false;
    f.workgroup_bytes = uint32_t(wg);
    return true;
}

void describe_override_interface(Stage stage, std::span<const ParamSlot> slots, const std::vector<SigElement>& isg,
                                 const std::vector<SigElement>& osg, const OverrideSpirvFacts& f, Description& D) {
    constexpr uint32_t kSvTarget = 64; // OSG1: SV_Target
    auto declared = [](uint64_t locations, const SigElement& e) {
        const int loc = location_of(e.semantic, e.index);
        return e.system_value == 0 && loc >= 0 && loc < 64 && (locations >> loc & 1) != 0;
    };
    auto at_location = [](const SigElement& e) { return sig_element(e, uint32_t(location_of(e.semantic, e.index))); };
    // The fetched vertex attributes (shell_vertex.cpp / shell_geometry.cpp ExportShell): every plain ISG1 element at
    // its register, when the program fetches any.
    auto fetched_inputs = [&] {
        if (f.in_locations)
            for (const SigElement& e : isg)
                if (e.system_value == 0)
                    D.inputs.push_back(sig_element(e, e.reg));
    };
    SlotMap m;
    std::string why;
    switch (stage) {
    case Stage::vertex: {
        fetched_inputs();
        if (slot_map(slots, osg, SlotSide::vertex_outputs, m, why))
            for (uint32_t p = 0; p < 32; p++)
                for (const auto* c4 : {&m.comp[p], &m.hi_comp[p]})
                    for (uint32_t k = 0; k < 4; k++) {
                        const int16_t e = (*c4)[k];
                        bool first = e >= 0 && declared(f.out_locations, osg[e]);
                        for (uint32_t j = 0; j < k; j++)
                            first &= (*c4)[j] != e;
                        if (first)
                            D.outputs.push_back(at_location(osg[e]));
                    }
        if (f.out_position)
            for (const SigElement& e : osg)
                if (e.system_value == 1)
                    D.outputs.push_back(sig_element(e, ~0u));
        if (f.out_clip || f.out_cull) {
            for (const SigElement& e : osg)
                if ((e.system_value == 2 && f.out_clip) || (e.system_value == 3 && f.out_cull))
                    D.outputs.push_back(sig_element(e, ~0u));
            D.clip_distances = f.out_clip ? uint8_t(distances(osg, 2)) : 0;
            D.cull_distances = f.out_cull ? uint8_t(distances(osg, 3)) : 0;
        }
        break;
    }
    case Stage::export_vertex:
        fetched_inputs();
        describe_elements(osg, D.outputs);
        break;
    case Stage::geometry:
        describe_elements(isg, D.inputs);
        describe_elements(osg, D.outputs);
        break;
    case Stage::pixel:
        if (slot_map(slots, isg, SlotSide::pixel_inputs, m, why))
            for (uint32_t a = 0; a < 32; a++)
                for (uint32_t h = 0; h < 2; h++) {
                    const int32_t first_e = h ? m.hi_elem[a] : m.elem[a];
                    const auto& c4 = h ? m.hi_comp[a] : m.comp[a];
                    for (uint32_t k = 0; k < 4; k++) {
                        const int32_t e = k == 0 ? first_e : c4[k];
                        bool first = e >= 0 && declared(f.in_locations, isg[e]) && (k == 0 || e != first_e);
                        for (uint32_t j = 1; j < k; j++)
                            first &= c4[j] != e;
                        if (first)
                            D.inputs.push_back(at_location(isg[e]));
                    }
                }
        for (uint32_t t = 0; t < 8; t++)
            if (f.out_targets >> t & 1)
                for (const SigElement& e : osg)
                    if (e.system_value == kSvTarget && e.index == t)
                        D.outputs.push_back(sig_element(e, t));
        D.input_words = f.in_words;
        break;
    case Stage::mesh: {
        if (slot_map(slots, osg, SlotSide::vertex_outputs, m, why))
            for (uint32_t p = 0; p < 32; p++)
                for (uint32_t h = 0; h < (m.packed[p] ? 2u : 1u); h++) {
                    const auto& c4 = h ? m.hi_comp[p] : m.comp[p];
                    for (uint32_t k = 0; k < 4; k++) {
                        const int16_t e = c4[k];
                        bool first = e >= 0 && declared(f.out_locations, osg[e]);
                        for (uint32_t j = 0; j < k; j++)
                            first &= c4[j] != e;
                        if (first)
                            D.outputs.push_back(at_location(osg[e]));
                    }
                }
        if (f.out_position) {
            const bool pos_d = f.out_clip || f.out_cull;
            D.clip_distances = pos_d ? uint8_t(distances(osg, 2)) : 0;
            D.cull_distances = pos_d ? uint8_t(distances(osg, 3)) : 0;
            for (const SigElement& e : osg)
                if (e.system_value == 1 || (pos_d && (e.system_value == 2 || e.system_value == 3)))
                    D.outputs.push_back(sig_element(e, ~0u));
        }
        break;
    }
    case Stage::compute:
        break;
    }
}

} // namespace xlat::ir
