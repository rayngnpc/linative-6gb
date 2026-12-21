#include "spv_opt_internal.h"
#include "xlat/heap_trace.h"

#include <cstddef>

namespace xlat {
namespace {

using namespace spv;

constexpr uint16_t kOpConvertPtrToU = 117;
constexpr uint16_t kOpCopyMemory = 63;
constexpr uint16_t kOpCopyMemorySized = 64;

struct Access {
    uint32_t pointer = 0, bytes = 0, alignment = 0;
    bool writes = false;
};

struct TraceModule {
    Module m;
    uint32_t u32 = 0, u64 = 0, void_type = 0, fn = 0;
    uint32_t ptr_u32 = 0, ptr_u64 = 0, push_ptr = 0, fn_type = 0;

    uint32_t c32(uint32_t n) { return m.intern(OpConstant, {u32, n}, true); }
    uint32_t c64(uint64_t n) { return m.intern(OpConstant, {u64, uint32_t(n), uint32_t(n >> 32)}, true); }

    // Emit a helper rather than change any existing block boundaries, phi predecessors or convergence.
    void declare(uint32_t push, uint32_t member, uint32_t uint_type, uint32_t uint64_type, uint32_t bool_type,
                 uint32_t v_type, bool vulkan_model) {
        u32 = uint_type;
        u64 = uint64_type;
        void_type = v_type;
        if (!ptr_u32)
            ptr_u32 = m.t_ptr(PhysicalStorageBuffer, u32);
        if (!ptr_u64)
            ptr_u64 = m.t_ptr(PhysicalStorageBuffer, u64);
        if (!push_ptr)
            push_ptr = m.t_ptr(PushConstant, u64);
        const uint32_t params[] = {u64, u32};
        if (!fn_type)
            fn_type = m.t_fn(void_type, params, 2);
        fn = m.id();
        const uint32_t address = m.id(), writes = m.id();
        m.op0(OpFunction, {void_type, fn, 0, fn_type});
        m.op0(OpFunctionParameter, {u64, address});
        m.op0(OpFunctionParameter, {u32, writes});
        m.op0(OpLabel, {m.id()});

        const uint32_t push_addr = m.op(OpAccessChain, push_ptr, {push, c32(member)});
        const uint32_t trace = m.op(OpLoad, u64, {push_addr});
        const uint32_t aligned = MemAligned | (vulkan_model ? MemNonPrivatePointer : 0u);
        auto header = [&](uint64_t off) {
            const uint32_t addr = m.op(OpIAdd, u64, {trace, c64(off)});
            const uint32_t ptr = m.op(OpConvertUToPtr, ptr_u64, {addr});
            return m.op(OpLoad, u64, {ptr, aligned, 8});
        };
        const uint32_t base = header(offsetof(HeapTraceHeader, heap_address));
        const uint32_t size = header(offsetof(HeapTraceHeader, heap_bytes));
        const uint32_t delta = m.op(OpISub, u64, {address, base});
        const uint32_t inside = m.op(OpULessThan, bool_type, {delta, size});
        const uint32_t record = m.id(), done = m.id();
        m.op0(OpSelectionMerge, {done, 0});
        m.op0(OpBranchConditional, {inside, record, done});
        m.op0(OpLabel, {record});

        const uint32_t slot = m.op(OpShiftRightLogical, u64, {delta, c32(5)});
        const uint32_t word = m.op(OpShiftRightLogical, u64, {slot, c32(5)});
        const uint32_t byte = m.op(OpShiftLeftLogical, u64, {word, c32(2)});
        const uint32_t offset = m.op(OpIAdd, u64, {byte, c64(sizeof(HeapTraceHeader))});
        const uint32_t bitmap = m.op(OpIAdd, u64, {trace, offset});
        const uint32_t bit_index = m.op(OpBitwiseAnd, u32, {m.op(OpUConvert, u32, {slot}), c32(31)});
        const uint32_t bit = m.op(OpShiftLeftLogical, u32, {c32(1), bit_index});
        auto atomic_or = [&](uint32_t addr, uint32_t val) {
            const uint32_t ptr = m.op(OpConvertUToPtr, ptr_u32, {addr});
            m.op(OpAtomicOr, u32, {ptr, c32(vulkan_model ? 5 : 1), c32(0), val});
        };
        atomic_or(bitmap, bit);
        const uint32_t write_header = m.id(), marked = m.id();
        const uint32_t wrote = m.op(OpINotEqual, bool_type, {writes, c32(0)});
        m.op0(OpSelectionMerge, {marked, 0});
        m.op0(OpBranchConditional, {wrote, write_header, marked});
        m.op0(OpLabel, {write_header});
        atomic_or(m.op(OpIAdd, u64, {trace, c64(offsetof(HeapTraceHeader, heap_written))}), writes);
        m.op0(OpBranch, {marked});
        m.op0(OpLabel, {marked});
        m.op0(OpBranch, {done});
        m.op0(OpLabel, {done});
        m.op0(OpReturn, {});
        m.op0(OpFunctionEnd, {});
    }

    void access(const Access& access, std::vector<uint32_t>& dst) {
        const uint32_t address = m.id();
        Module::put(dst, kOpConvertPtrToU, {u64, address, access.pointer});
        const uint32_t writes = c32(access.writes ? 1 : 0);
        Module::put(dst, OpFunctionCall, {void_type, m.id(), fn, address, writes});
        // An aligned access whose width fits its alignment cannot straddle a slot. Otherwise check both endpoints.
        if (access.bytes > 1 && (access.bytes > access.alignment || kHeapTraceSlotBytes % access.alignment != 0)) {
            const uint32_t last = m.id();
            Module::put(dst, OpIAdd, {u64, last, address, c64(access.bytes - 1)});
            Module::put(dst, OpFunctionCall, {void_type, m.id(), fn, last, writes});
        }
    }
};

} // namespace

bool instrument_heap_trace(std::vector<uint32_t>& words, uint32_t push_offset, std::string& why) {
    const auto fail = [&](const char* message) {
        why = message;
        return false;
    };
    if (words.size() < 5 || words[0] != 0x07230203 || push_offset % 8)
        return fail("invalid SPIR-V or trace push offset");

    // Physical pointer IDs and pointee widths from the final module. This includes aliases and accesses widened or
    // rewritten by the optimizer, independently of the original SGPR/VGPR address provenance.
    const uint32_t bound = words[3];
    std::vector<uint32_t> physical_pointee(bound), value_type(bound), type_bytes(bound);
    std::vector<size_t> offsets;
    uint32_t u32 = 0, u64 = 0, bool_type = 0, void_type = 0, push = 0, push_ptr_type = 0, push_struct = 0;
    size_t first_type = 0, first_fn = 0, push_type_at = 0;
    bool physical = false, vulkan_model = false, entry_point = false;
    for (size_t i = 5; i < words.size();) {
        const uint32_t* w = words.data() + i;
        const uint32_t wc = w[0] >> 16;
        const uint16_t op = uint16_t(w[0]);
        if (!wc || wc > words.size() - i)
            return fail("malformed SPIR-V instruction");
        offsets.push_back(i);
        if (!first_type && op >= OpTypeVoid && op <= OpTypeFunction)
            first_type = i;
        switch (op) {
        case OpMemoryModel:
            physical = w[1] == AddressingPhysicalStorageBuffer64;
            vulkan_model = w[2] == 3;
            break;
        case OpEntryPoint:
            if (entry_point)
                return fail("expected one shader entry point");
            entry_point = true;
            break;
        case OpTypeVoid:
            void_type = w[1];
            break;
        case OpTypeBool:
            bool_type = w[1];
            break;
        case OpTypeInt:
            if (!w[3] && w[2] == 32)
                u32 = w[1];
            if (!w[3] && w[2] == 64)
                u64 = w[1];
            [[fallthrough]];
        case OpTypeFloat:
            type_bytes.at(w[1]) = w[2] / 8;
            break;
        case OpTypeVector:
            type_bytes.at(w[1]) = type_bytes.at(w[2]) * w[3];
            break;
        case OpTypePointer:
            if (w[2] == PushConstant)
                value_type.at(w[1]) = w[3];
            if (w[2] == PhysicalStorageBuffer)
                physical_pointee.at(w[1]) = w[3];
            break;
        case OpTypeUntypedPointerKHR:
            if (w[2] == PhysicalStorageBuffer)
                return fail("untyped physical pointer");
            break;
        case OpVariable:
            if (w[3] == PushConstant) {
                if (push)
                    return fail("multiple push blocks");
                push = w[2];
                push_ptr_type = w[1];
            }
            break;
        case OpFunction:
            if (!first_fn)
                first_fn = i;
            break;
        default:
            break;
        }
        if (first_fn && wc >= 3 && ir::spv_opt::has_result_id(op) && w[1] < bound && physical_pointee[w[1]])
            value_type.at(w[2]) = w[1];
        i += wc;
    }
    if (!entry_point || !first_fn)
        return fail("expected a shader body");
    if (!physical)
        return true;
    if (!push || !u32 || !u64)
        return fail("shader module lacks the physical descriptor ABI");

    push_struct = value_type.at(push_ptr_type);
    uint32_t member = 0;
    std::vector<Access> accesses(offsets.size());
    for (size_t j = 0; j < offsets.size(); ++j) {
        const size_t i = offsets[j];
        const uint32_t* w = words.data() + i;
        const uint32_t wc = w[0] >> 16;
        const uint16_t op = uint16_t(w[0]);
        if (op == OpTypeStruct && w[1] == push_struct) {
            push_type_at = i;
            member = wc - 2;
        }
        if (op == OpMemberDecorate && w[1] == push_struct && w[3] == DecOffset && w[4] >= push_offset)
            return fail("trace push address overlaps the shader push layout");
        if (i < first_fn)
            continue;
        const auto pointee = [&](uint32_t id) { return physical_pointee.at(value_type.at(id)); };
        if (op == kOpCopyMemory || op == kOpCopyMemorySized) {
            if (pointee(w[1]) || pointee(w[2]))
                return fail("unsupported physical memory copy");
            continue;
        }
        const bool atomic = op >= OpAtomicLoad && op <= OpAtomicXor;
        if (op != OpLoad && op != OpStore && !atomic)
            continue;
        const bool no_result = op == OpStore || op == OpAtomicStore;
        const uint32_t ptr_operand = no_result ? 1 : 3;
        const uint32_t pointer = w[ptr_operand], data_type = pointee(pointer);
        if (!data_type)
            continue;
        const uint32_t bytes = type_bytes.at(data_type);
        if (!bytes || bytes > kHeapTraceSlotBytes)
            return fail("unsupported physical access width");
        const uint32_t mask = no_result ? 3 : 4;
        const uint32_t alignment = atomic ? bytes : (wc > mask + 1 && (w[mask] & MemAligned) ? w[mask + 1] : 1);
        accesses[j] = {pointer, bytes, alignment, op != OpLoad && op != OpAtomicLoad};
    }
    if (!push_type_at)
        return fail("missing shader push layout");

    TraceModule trace;
    trace.m.bound = bound;
    for (const size_t i : offsets) {
        if (i >= first_fn)
            break;
        const uint32_t* w = words.data() + i;
        const uint16_t op = uint16_t(w[0]);
        if (op == OpTypePointer && w[2] == PhysicalStorageBuffer && w[3] == u32)
            trace.ptr_u32 = w[1];
        if (op == OpTypePointer && w[2] == PhysicalStorageBuffer && w[3] == u64)
            trace.ptr_u64 = w[1];
        if (op == OpTypePointer && w[2] == PushConstant && w[3] == u64)
            trace.push_ptr = w[1];
        if (op == OpTypeFunction && (w[0] >> 16) == 5 && w[2] == void_type && w[3] == u64 && w[4] == u32)
            trace.fn_type = w[1];
    }
    trace.declare(push, member, u32, u64, bool_type ? bool_type : trace.m.t_bool(),
                  void_type ? void_type : trace.m.t_void(), vulkan_model);
    std::vector<uint32_t> dst(words.begin(), words.begin() + 5);
    dst.reserve(words.size() + trace.m.code.size());
    size_t body_at = 0;
    for (size_t j = 0; j < offsets.size(); ++j) {
        const size_t i = offsets[j];
        const uint32_t wc = words[i] >> 16;
        if (i == first_type)
            Module::put(dst, OpMemberDecorate, {push_struct, member, DecOffset, push_offset});
        if (i == first_fn)
            body_at = dst.size();
        if (accesses[j].pointer)
            trace.access(accesses[j], dst);
        if (i == push_type_at) {
            dst.push_back(((wc + 1) << 16) | OpTypeStruct);
            dst.insert(dst.end(), words.begin() + i + 1, words.begin() + i + wc);
            dst.push_back(u64);
        } else {
            dst.insert(dst.end(), words.begin() + i, words.begin() + i + wc);
        }
    }
    // Access-site constants can be interned while writing the body.
    dst.insert(dst.begin() + body_at, trace.m.globals.begin(), trace.m.globals.end());
    dst.insert(dst.end(), trace.m.code.begin(), trace.m.code.end());
    dst[3] = trace.m.bound;
    words = std::move(dst);
    return true;
}

} // namespace xlat
