// A small SPIR-V writer: sections in the order the specification requires, types and constants interned per
// module, words written straight into vectors. The numbers are the Khronos specification's (SPIR-V 1.6 and the
// extensions named), written out here so that the library needs no header package; each was checked against the
// Khronos spirv.h when it was written.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace xlat::spv {

enum Op : uint16_t {
    OpUndef = 1,
    OpName = 5,
    OpExtension = 10,
    OpExtInstImport = 11,
    OpExtInst = 12,
    OpMemoryModel = 14,
    OpEntryPoint = 15,
    OpExecutionMode = 16,
    OpExecutionModeId = 331, // an execution mode whose operands are ids
    OpCapability = 17,
    OpTypeVoid = 19,
    OpTypeBool = 20,
    OpTypeInt = 21,
    OpTypeFloat = 22,
    OpTypeVector = 23,
    OpTypeImage = 25,
    OpTypeSampler = 26,
    OpTypeSampledImage = 27,
    OpTypeArray = 28,
    OpTypeRuntimeArray = 29,
    OpTypeStruct = 30,
    OpTypePointer = 32,
    OpTypeFunction = 33,
    OpConstantTrue = 41,
    OpConstantFalse = 42,
    OpConstant = 43,
    OpConstantComposite = 44,
    OpSpecConstant = 50,
    OpFunction = 54,
    OpFunctionParameter = 55,
    OpFunctionEnd = 56,
    OpFunctionCall = 57,
    OpVariable = 59,
    OpImageTexelPointer = 60,
    OpLoad = 61,
    OpStore = 62,
    OpAccessChain = 65,
    OpDecorate = 71,
    OpMemberDecorate = 72,
    OpVectorExtractDynamic = 77,
    OpVectorInsertDynamic = 78,
    OpVectorShuffle = 79,
    OpCompositeConstruct = 80,
    OpCompositeExtract = 81,
    OpCopyObject = 83,
    OpSampledImage = 86,
    OpImageSampleImplicitLod = 87,
    OpImageSampleExplicitLod = 88,
    OpImageSampleDrefImplicitLod = 89,
    OpImageSampleDrefExplicitLod = 90,
    OpImageFetch = 95,
    OpImageGather = 96,
    OpImageDrefGather = 97,
    OpImageRead = 98,
    OpImageWrite = 99,
    OpImage = 100,
    OpImageQuerySizeLod = 103,
    OpImageQuerySize = 104,
    OpImageQueryLod = 105,
    OpImageQueryLevels = 106,
    OpImageQuerySamples = 107,
    OpConvertUToF = 112,
    OpUConvert = 113,
    OpConvertUToPtr = 120,
    OpBitcast = 124,
    OpFNegate = 127,
    OpIAdd = 128,
    OpFAdd = 129,
    OpISub = 130,
    OpFSub = 131,
    OpIMul = 132,
    OpFMul = 133,
    OpFDiv = 136,
    OpAll = 155,
    OpLogicalEqual = 164,
    OpLogicalNotEqual = 165,
    OpLogicalOr = 166,
    OpLogicalAnd = 167,
    OpLogicalNot = 168,
    OpSelect = 169,
    OpIEqual = 170,
    OpINotEqual = 171,
    OpUGreaterThan = 172,
    OpUGreaterThanEqual = 174,
    OpULessThan = 176,
    OpULessThanEqual = 178,
    OpShiftRightLogical = 194,
    OpShiftRightArithmetic = 195,
    OpShiftLeftLogical = 196,
    OpBitwiseOr = 197,
    OpBitwiseXor = 198,
    OpBitwiseAnd = 199,
    OpNot = 200,
    OpBitFieldUExtract = 203,
    OpBitCount = 205,
    OpEmitVertex = 218,
    OpEndPrimitive = 219,
    OpControlBarrier = 224,
    OpAtomicLoad = 227,
    OpAtomicStore = 228,
    OpAtomicExchange = 229,
    OpAtomicCompareExchange = 230,
    OpAtomicIAdd = 234,
    OpAtomicISub = 235,
    OpAtomicSMin = 236,
    OpAtomicUMin = 237,
    OpAtomicSMax = 238,
    OpAtomicUMax = 239,
    OpAtomicAnd = 240,
    OpAtomicOr = 241,
    OpAtomicXor = 242,
    OpPhi = 245,
    OpLoopMerge = 246,
    OpSelectionMerge = 247,
    OpLabel = 248,
    OpBranch = 249,
    OpBranchConditional = 250,
    OpSwitch = 251,
    OpReturn = 253,
    OpReturnValue = 254,
    OpUnreachable = 255,
    OpGroupNonUniformElect = 333,
    OpGroupNonUniformAll = 334,
    OpGroupNonUniformAny = 335,
    OpGroupNonUniformAllEqual = 336,
    OpGroupNonUniformBroadcast = 337,
    OpGroupNonUniformBroadcastFirst = 338,
    OpGroupNonUniformBallot = 339,
    OpGroupNonUniformShuffle = 345,
    OpGroupNonUniformShuffleXor = 346,
    OpGroupNonUniformQuadBroadcast = 365,
    OpGroupNonUniformQuadSwap = 366,
    OpTypeUntypedPointerKHR = 4417,      // SPV_KHR_untyped_pointers
    OpUntypedVariableKHR = 4418,         // SPV_KHR_untyped_pointers
    OpUntypedAccessChainKHR = 4419,      // SPV_KHR_untyped_pointers
    OpFmaKHR = 4427,                     // SPV_KHR_fma: rounded once on every device that has the extension
    OpGroupNonUniformRotateKHR = 4431,   // SPV_KHR_subgroup_rotate
    OpSDot = 4450,                       // SPV_KHR_integer_dot_product
    OpUDot = 4451,                       // SPV_KHR_integer_dot_product
    OpGroupNonUniformQuadAllKHR = 5110,  // SPV_KHR_quad_control: true if predicate holds in all lanes of the 2x2 quad
    OpGroupNonUniformQuadAnyKHR = 5111,  // SPV_KHR_quad_control: true if predicate holds in any lane of the 2x2 quad
    OpGroupNonUniformPartitionNV = 5296, // SPV_NV_shader_subgroup_partitioned
    OpRawAccessChainNV = 5398,           // SPV_NV_raw_access_chains
    OpAssumeTrueKHR = 5630,              // SPV_KHR_expect_assume
};

enum : uint32_t {
    // capabilities
    CapShader = 1,
    CapGeometry = 2,
    CapInt64 = 11,
    CapInt64Atomics = 12,
    CapInt16 = 22,
    CapImageGatherExtended = 25,
    CapStorageImageMultisample = 27,
    CapClipDistance = 32,
    CapCullDistance = 33,
    CapImageCubeArray = 34,
    CapInt8 = 39,
    CapMinLod = 42,
    CapSampled1D = 43,
    CapImage1D = 44,
    CapSampledCubeArray = 45,
    CapSampledBuffer = 46,
    CapImageBuffer = 47,
    CapStorageImageExtendedFormats = 49,
    CapImageQuery = 50,
    CapStorageImageReadWithoutFormat = 55,
    CapStorageImageWriteWithoutFormat = 56,
    CapGroupNonUniform = 61,
    CapGroupNonUniformVote = 62,
    CapGroupNonUniformArithmetic = 63,
    CapGroupNonUniformBallot = 64,
    CapGroupNonUniformShuffle = 65,
    CapGroupNonUniformShuffleRelative = 66,
    CapGroupNonUniformQuad = 68,
    CapDrawParameters = 4427,
    CapWorkgroupMemoryExplicitLayoutKHR = 4428,
    CapWorkgroupMemoryExplicitLayout16BitAccessKHR = 4430,
    CapStorageBuffer16BitAccess = 4433,
    CapStorageBuffer8BitAccess = 4448,
    CapUntypedPointersKHR = 4473,
    CapInt64ImageEXT = 5016,  // SPV_EXT_shader_image_int64
    CapQuadControlKHR = 5087, // SPV_KHR_quad_control
    CapSignedZeroInfNanPreserve = 4466,
    CapFragmentBarycentricKHR = 5284,
    CapGroupNonUniformPartitionedNV = 5297,
    CapShaderNonUniform = 5301,
    CapRuntimeDescriptorArray = 5302,
    CapUniformTexelBufferArrayDynamicIndexing = 5304,
    CapStorageTexelBufferArrayDynamicIndexing = 5305,
    CapSampledImageArrayNonUniformIndexing = 5307,
    CapStorageBufferArrayNonUniformIndexing = 5308,
    CapStorageImageArrayNonUniformIndexing = 5309,
    CapUniformTexelBufferArrayNonUniformIndexing = 5311,
    CapStorageTexelBufferArrayNonUniformIndexing = 5312,
    CapVulkanMemoryModel = 5345,
    CapVulkanMemoryModelDeviceScope = 5346,
    CapPhysicalStorageBufferAddresses = 5347,
    CapComputeDerivativeGroupLinearKHR = 5350, // SPV_KHR_compute_shader_derivatives
    CapRawAccessChainsNV = 5414,
    CapExpectAssumeKHR = 5629,
    CapDotProductInput4x8BitPacked = 6018,
    CapDotProduct = 6019,
    CapGroupNonUniformRotateKHR = 6026,
    CapFloatControls2 = 6029,
    CapFMAKHR = 6030,
    // execution models and modes
    ModelVertex = 0,
    ModelGeometry = 3,
    ModelFragment = 4,
    ModelGLCompute = 5,
    ModeInvocations = 0,
    ModeOriginUpperLeft = 7,
    ModeDepthReplacing = 12,
    ModeDepthGreater = 14,
    ModeDepthLess = 15,
    ModeLocalSize = 17,
    ModeTriangles = 22,
    ModeOutputVertices = 26,
    ModeOutputTriangleStrip = 29,
    ModeSubgroupUniformControlFlowKHR = 4421,
    ModeSignedZeroInfNanPreserve = 4461,
    ModeQuadDerivativesKHR = 5088,       // SPV_KHR_quad_control
    ModeRequireFullQuadsKHR = 5089,      // SPV_KHR_quad_control (Fragment only)
    ModeDerivativeGroupLinearKHR = 5290, // SPV_KHR_compute_shader_derivatives
    ModeMaximallyReconvergesKHR = 6023,  // SPV_KHR_maximal_reconvergence
    ModeFPFastMathDefault = 6028,        // SPV_KHR_float_controls2 (operands are ids: OpExecutionModeId)
    AddressingPhysicalStorageBuffer64 = 5348,
    MemoryGLSL450 = 1,
    MemoryVulkan = 3,
    // scopes and memory semantics
    ScopeDevice = 1,
    ScopeWorkgroup = 2,
    ScopeSubgroup = 3,
    MemSemAcquire = 0x2,
    MemSemRelease = 0x4,
    MemSemAcquireRelease = 0x8,
    MemSemUniformMemory = 0x40,
    MemSemSubgroupMemory = 0x80,
    MemSemWorkgroupMemory = 0x100,
    MemSemImageMemory = 0x800,
    MemSemMakeAvailable = 0x2000,
    MemSemMakeVisible = 0x4000,
    // storage classes
    UniformConstant = 0,
    Input = 1,
    Uniform = 2,
    Output = 3,
    Workgroup = 4,
    Private = 6,
    Function = 7,
    PushConstant = 9,
    Image = 11,
    StorageBuffer = 12,
    PhysicalStorageBuffer = 5349,
    // image dimensions
    DimBuffer = 5,
    // decorations
    DecSpecId = 1,
    DecBlock = 2,
    DecArrayStride = 6,
    DecBuiltIn = 11,
    DecNonWritable = 24,
    DecFlat = 14,
    DecFPFastMathMode = 40,
    DecNoContraction = 42,
    DecLocation = 30,
    DecComponent = 31,
    DecIndex = 32,
    DecBinding = 33,
    DecDescriptorSet = 34,
    DecOffset = 35,
    DecPerVertexKHR = 5285,
    DecNonUniform = 5300,
    // built-ins
    BuiltInPosition = 0,
    BuiltInClipDistance = 3,
    BuiltInCullDistance = 4,
    BuiltInFragCoord = 15,
    BuiltInFrontFacing = 17,
    BuiltInFragDepth = 22,
    BuiltInWorkgroupId = 26,
    BuiltInLocalInvocationId = 27,
    BuiltInGlobalInvocationId = 28,
    BuiltInLocalInvocationIndex = 29,
    BuiltInSubgroupSize = 36,
    BuiltInSubgroupId = 40,
    BuiltInSubgroupLocalInvocationId = 41,
    BuiltInVertexIndex = 42,
    BuiltInInstanceIndex = 43,
    BuiltInBaseVertex = 4424,
    BuiltInBaseInstance = 4425,
    BuiltInBaryCoordKHR = 5286,
    // operands
    MemVolatile = 1,
    MemAligned = 2,
    MemMakePointerAvailable = 0x8,
    MemMakePointerVisible = 0x10,
    MemNonPrivatePointer = 0x20,
    FPFastMathNotNaN = 0x1,
    FPFastMathNotInf = 0x2,
    FPFastMathNSZ = 0x4,
    FPFastMathAllowRecip = 0x8,
    FPFastMathAllowContract = 0x10000,
    FPFastMathAllowReassoc = 0x20000,
    FPFastMathAllowTransform = 0x40000,
    RawAccessChainRobustnessPerComponentNV = 1,
    RawAccessChainRobustnessPerElementNV = 2,
    PackedVectorFormat4x8Bit = 0,
    ImageBias = 1,
    ImageLod = 2,
    ImageGrad = 4,
    ImageConstOffset = 8,
    ImageOffset = 16,
    ImageSample = 64,
    ImageMinLod = 128,
    ImageMakeTexelAvailable = 0x100,
    ImageMakeTexelVisible = 0x200,
    ImageNonPrivateTexel = 0x400,
    ImageVolatileTexel = 0x800,
    Dim1D = 0,
    Dim2D = 1,
    Dim3D = 2,
    DimCube = 3,
    // function controls
    FnCtrlNone = 0,
    FnCtrlInline = 1,
    FnCtrlDontInline = 2,
    // loop controls
    LoopCtrlNone = 0,
    LoopCtrlUnroll = 1,
    LoopCtrlDontUnroll = 2,
    // image formats (for OpTypeImage)
    ImgFmtUnknown = 0,
    ImgFmtR32f = 3,
    ImgFmtR32i = 24,
    ImgFmtR32ui = 33,
    ImgFmtR64ui = 40,
    ImgFmtR64i = 41,
};

class Module {
  public:
    std::vector<uint32_t> caps, exts, imports, model, entries, modes, debug, annots, globals, code;
    uint32_t bound = 1;

    uint32_t id() { return bound++; }

    static void put(std::vector<uint32_t>& s, uint16_t op, std::initializer_list<uint32_t> a) {
        s.push_back(uint32_t(a.size() + 1) << 16 | op);
        s.insert(s.end(), a.begin(), a.end());
    }
    static void put(std::vector<uint32_t>& s, uint16_t op, const uint32_t* a, size_t n) {
        s.push_back(uint32_t(n + 1) << 16 | op);
        s.insert(s.end(), a, a + n);
    }
    static void put_string(std::vector<uint32_t>& s, std::string_view str) {
        const size_t n = str.size() / 4 + 1;
        const size_t at = s.size();
        s.resize(at + n, 0);
        memcpy(&s[at], str.data(), str.size());
    }

    void capability(uint32_t c) {
        for (size_t k = 0; k < caps.size(); k += 2)
            if (caps[k + 1] == c)
                return;
        put(caps, OpCapability, {c});
    }
    void extension(std::string_view name) {
        for (auto& e : ext_names)
            if (e == name)
                return;
        ext_names.push_back(name);
        const size_t at = exts.size();
        exts.push_back(0);
        put_string(exts, name);
        exts[at] = uint32_t(exts.size() - at) << 16 | OpExtension;
    }
    void decorate(uint32_t target, uint32_t dec, std::initializer_list<uint32_t> args = {}) {
        annots.push_back(uint32_t(3 + args.size()) << 16 | OpDecorate);
        annots.push_back(target);
        annots.push_back(dec);
        annots.insert(annots.end(), args.begin(), args.end());
    }
    void member_decorate(uint32_t type, uint32_t member, uint32_t dec, std::initializer_list<uint32_t> args = {}) {
        annots.push_back(uint32_t(4 + args.size()) << 16 | OpMemberDecorate);
        annots.push_back(type);
        annots.push_back(member);
        annots.push_back(dec);
        annots.insert(annots.end(), args.begin(), args.end());
    }

    // Interned declarations in the globals section (types, constants): the same operands give the same id.
    uint32_t intern(uint16_t op, const uint32_t* a, size_t n, bool has_type = false) {
        if (n <= kShortKey) { // the common case (types, scalar constants): a flat table, no allocation
            uint32_t k[kShortKey + 1] = {uint32_t(op) | uint32_t(n) << 16};
            std::copy(a, a + n, k + 1);
            uint64_t h = 0x9e3779b97f4a7c15ull;
            for (size_t j = 0; j <= n; j++)
                h = (h ^ k[j]) * 0xbf58476d1ce4e5b9ull;
            h ^= h >> 29;
            if (short_.empty())
                short_.resize(1024);
            for (size_t mask = short_.size() - 1, at = h & mask;; at = (at + 1) & mask) {
                Short& e = short_[at];
                if (!e.id) {
                    const uint32_t r = emit_global(op, a, n, has_type);
                    memcpy(e.k, k, sizeof k);
                    e.id = r;
                    if (++short_used_ * 10 > short_.size() * 7)
                        rehash_short();
                    return r;
                }
                if (!memcmp(e.k, k, sizeof k))
                    return e.id;
            }
        }
        key_.assign(1, op);
        key_.insert(key_.end(), a, a + n);
        auto it = interned_.find(key_);
        if (it != interned_.end())
            return it->second;
        const uint32_t r = emit_global(op, a, n, has_type);
        interned_.emplace(key_, r);
        return r;
    }
    uint32_t intern(uint16_t op, std::initializer_list<uint32_t> a, bool has_type = false) {
        return intern(op, a.begin(), a.size(), has_type);
    }
    uint32_t emit_global(uint16_t op, const uint32_t* a, size_t n, bool has_type) {
        const uint32_t r = id();
        if (op == OpConstant && n == 2)
            c32_.push_back({r, a[1]});
        globals.push_back(uint32_t(n + 2) << 16 | op);
        const uint32_t* p = a;
        if (has_type)
            globals.push_back(*p++);
        globals.push_back(r);
        globals.insert(globals.end(), p, a + n);
        return r;
    }
    uint32_t emit_global(uint16_t op, std::initializer_list<uint32_t> a, bool has_type) {
        return emit_global(op, a.begin(), a.size(), has_type);
    }
    uint32_t t_void() { return intern(OpTypeVoid, {}); }
    uint32_t t_bool() { return intern(OpTypeBool, {}); }
    uint32_t t_u32() { return tu32_ ? tu32_ : (tu32_ = intern(OpTypeInt, {32, 0})); }
    uint32_t t_i32() { return intern(OpTypeInt, {32, 1}); }
    uint32_t t_u64() { return tu64_ ? tu64_ : (tu64_ = intern(OpTypeInt, {64, 0})); }
    uint32_t t_f32() { return intern(OpTypeFloat, {32}); }
    uint32_t t_vec(uint32_t t, uint32_t n) { return intern(OpTypeVector, {t, n}); }
    uint32_t t_ptr(uint32_t sc, uint32_t t) { return intern(OpTypePointer, {sc, t}); }
    uint32_t t_untyped_ptr(uint32_t sc) { return intern(OpTypeUntypedPointerKHR, {sc}); }
    uint32_t t_fn(uint32_t ret) { return intern(OpTypeFunction, {ret}); }
    uint32_t t_fn(uint32_t ret, const uint32_t* params, size_t n) {
        std::vector<uint32_t> a;
        a.reserve(1 + n);
        a.push_back(ret);
        a.insert(a.end(), params, params + n);
        return intern(OpTypeFunction, a.data(), a.size());
    }
    uint32_t t_array(uint32_t t, uint32_t n) { return intern(OpTypeArray, {t, c_u32(n)}); }
    // Non-interned array for Workgroup variables so they never share an ArrayStride-decorated push-constant array.
    uint32_t t_array_plain(uint32_t t, uint32_t n) { return emit_global(OpTypeArray, {t, c_u32(n)}, false); }
    uint32_t c_u32(uint32_t v) { return intern(OpConstant, {t_u32(), v}, true); }
    uint32_t c_u64(uint64_t v) { return intern(OpConstant, {t_u64(), uint32_t(v), uint32_t(v >> 32)}, true); }
    uint32_t c_f32(float f) {
        uint32_t v;
        memcpy(&v, &f, 4);
        return intern(OpConstant, {t_f32(), v}, true);
    }
    // The value of a 32-bit scalar constant, when id is one.
    bool const32(uint32_t id, uint32_t& v) const {
        const auto it = std::lower_bound(c32_.begin(), c32_.end(), std::pair<uint32_t, uint32_t>{id, 0});
        if (it == c32_.end() || it->first != id)
            return false;
        v = it->second;
        return true;
    }
    uint32_t c_bool(bool b) { return intern(b ? OpConstantTrue : OpConstantFalse, {t_bool()}, true); }

    // A global variable (not interned).
    uint32_t variable(uint32_t ptr_type, uint32_t sc) {
        const uint32_t r = id();
        put(globals, OpVariable, {ptr_type, r, sc});
        return r;
    }
    uint32_t untyped_variable(uint32_t untyped_ptr_type, uint32_t sc, uint32_t data_type) {
        const uint32_t r = id();
        put(globals, OpUntypedVariableKHR, {untyped_ptr_type, r, sc, data_type});
        return r;
    }

    // Instructions in the current function.
    uint32_t op(uint16_t o, uint32_t type, const uint32_t* a, size_t n) {
        const uint32_t r = id();
        code.push_back(uint32_t(n + 3) << 16 | o);
        code.push_back(type);
        code.push_back(r);
        code.insert(code.end(), a, a + n);
        return r;
    }
    uint32_t op(uint16_t o, uint32_t type, std::initializer_list<uint32_t> a) {
        return op(o, type, a.begin(), a.size());
    }
    void op0(uint16_t o, std::initializer_list<uint32_t> a) { put(code, o, a); }
    void label(uint32_t l) { put(code, OpLabel, {l}); }

    std::vector<uint32_t> finish() const {
        std::vector<uint32_t> w = {0x07230203, 0x00010600, 0x00584c54 /* generator: 'XLT' */, bound, 0};
        for (auto* s : {&caps, &exts, &imports, &model, &entries, &modes, &debug, &annots, &globals, &code})
            w.insert(w.end(), s->begin(), s->end());
        return w;
    }

  private:
    struct VecHash {
        size_t operator()(const std::vector<uint32_t>& v) const {
            uint64_t h = 0x9e3779b97f4a7c15ull;
            for (uint32_t x : v)
                h = (h ^ x) * 0xbf58476d1ce4e5b9ull;
            return size_t(h ^ (h >> 31));
        }
    };
    static constexpr size_t kShortKey = 4;
    struct Short {
        uint32_t k[kShortKey + 1];
        uint32_t id;
    };
    std::vector<Short> short_;
    size_t short_used_ = 0;
    uint32_t tu32_ = 0, tu64_ = 0;
    void rehash_short() {
        std::vector<Short> old(short_.size() * 2);
        old.swap(short_);
        for (const Short& e : old) {
            if (!e.id)
                continue;
            const size_t n = e.k[0] >> 16;
            uint64_t h = 0x9e3779b97f4a7c15ull;
            for (size_t j = 0; j <= n; j++)
                h = (h ^ e.k[j]) * 0xbf58476d1ce4e5b9ull;
            h ^= h >> 29;
            size_t at = h & (short_.size() - 1);
            while (short_[at].id)
                at = (at + 1) & (short_.size() - 1);
            short_[at] = e;
        }
    }
    std::vector<uint32_t> key_;
    std::unordered_map<std::vector<uint32_t>, uint32_t, VecHash> interned_;
    std::vector<std::pair<uint32_t, uint32_t>> c32_; // (id, value) of each 32-bit scalar constant, in id order
    std::vector<std::string_view> ext_names;
};

} // namespace xlat::spv
