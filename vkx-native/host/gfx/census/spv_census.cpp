// perf-frametime gate 67: access census instrumentation (diagnostic, opt-in; census/spv_census.h CensusLayout).
// Rewrites a final single-entry-point SPIR-V module (translated or native-v1 pack) so every memory access the census
// can attribute ORs a bit into the census buffer whose device address sits in push bytes CensusLayout::kPushOffset:
//   - physical (translated) loads, stores and atomics: a descriptor slot when the address lies inside the resource heap
//     (header heap_address / heap_bytes), else a 64 KiB page in the read or write page bitmap;
//   - native-v1: loads from the heap-words SSBO (set 3 binding 4: slot = word index / 8), loads from / stores and
//     atomics through the SSBO partition array (set 3 binding 0: its array index);
//   - storage image / storage texel writes and image atomics through a descriptor array element: the element index.
// A store, atomic or image write it cannot attribute sets header flag bit 0 (the granule is incomplete). Nothing is
// recorded when the pushed address is 0. The original module is left intact on failure.
#include "spv_census.h"
#include "ir/spv_opt_internal.h"

#include <cstddef>
#include <unordered_map>

namespace xlat {
namespace {

using namespace spv;
using L = CensusLayout;

constexpr uint16_t kOpConvertPtrToU = 117;
constexpr uint16_t kOpCopyMemory = 63;
constexpr uint16_t kOpCopyMemorySized = 64;
constexpr uint16_t kOpImageTexelPointer = 60;
constexpr uint16_t kOpImageWrite = 99;
constexpr uint16_t kOpCopyObject = 83;
constexpr uint32_t kDecDescriptorSet = 34, kDecBinding = 33;
constexpr uint32_t kCapPhysicalStorageBufferAddresses = 5347;

struct Chain {
    uint32_t root = 0;              // the variable at the bottom of the access-chain stack
    std::vector<uint32_t> indices;  // all indices from the root, flattened
};

struct Site {
    enum Kind : uint8_t { None, Psb, Mark, Flag } kind = None;
    uint32_t pointer = 0, bytes = 0, alignment = 0; // Psb
    bool writes = false;
    uint32_t off = 0, mask = 0, index = 0; // Mark: bitmap offset, index mask, index id
    uint32_t shift = 0;                    // Mark: index >> shift first (heap words: 3)
    uint32_t index_type = 0;               // Mark: the index's type (converted to u32 at the call)
};

struct CensusModule {
    Module m;
    uint32_t u32 = 0, u64 = 0, bool_t = 0, void_t = 0;
    uint32_t ptr_u32 = 0, ptr_u64 = 0, push_ptr = 0;
    uint32_t fn_psb = 0, fn_mark = 0, fn_flag = 0;
    uint32_t ft_psb = 0, ft_mark = 0, ft_flag = 0; // existing function types to reuse (no duplicate type declarations)
    bool vulkan_model = false;

    uint32_t c32(uint32_t n) { return m.intern(OpConstant, {u32, n}, true); }
    uint32_t c64(uint64_t n) { return m.intern(OpConstant, {u64, uint32_t(n), uint32_t(n >> 32)}, true); }

    uint32_t trace_addr(uint32_t push, uint32_t member) {
        const uint32_t p = m.op(OpAccessChain, push_ptr, {push, c32(member)});
        return m.op(OpLoad, u64, {p});
    }
    // test, then OR: a bit already set (nearly every access after the first) costs one L2 load, not an atomic
    void atomic_or(uint32_t addr, uint32_t val) {
        const uint32_t ptr = m.op(OpConvertUToPtr, ptr_u32, {addr});
        // an atomic load (device scope, relaxed): served by L2, so it sees bits other warps already set; a plain load
        // may keep hitting a stale L1 line and turn every access into a serialized atomic (g67: ~1000x slower)
        const uint32_t old_v = m.op(OpAtomicLoad, u32, {ptr, c32(vulkan_model ? 5 : 1), c32(0)});
        const uint32_t missing = m.op(OpIEqual, bool_t, {m.op(OpBitwiseAnd, u32, {old_v, val}), c32(0)});
        const uint32_t set = m.id(), done = m.id();
        m.op0(OpSelectionMerge, {done, 0});
        m.op0(OpBranchConditional, {missing, set, done});
        m.op0(OpLabel, {set});
        m.op(OpAtomicOr, u32, {ptr, c32(vulkan_model ? 5 : 1), c32(0), val});
        m.op0(OpBranch, {done});
        m.op0(OpLabel, {done});
    }
    // if (trace != 0) { body } with trace loaded first; returns (trace) inside body via callback
    template <typename F> void guarded(uint32_t push, uint32_t member, F&& body) {
        const uint32_t trace = trace_addr(push, member);
        const uint32_t on = m.op(OpINotEqual, bool_t, {trace, c64(0)});
        const uint32_t yes = m.id(), done = m.id();
        m.op0(OpSelectionMerge, {done, 0});
        m.op0(OpBranchConditional, {on, yes, done});
        m.op0(OpLabel, {yes});
        body(trace);
        m.op0(OpBranch, {done});
        m.op0(OpLabel, {done});
    }
    void set_bit(uint32_t trace, uint32_t off, uint32_t idx32) {
        const uint32_t word = m.op(OpShiftRightLogical, u32, {idx32, c32(5)});
        const uint32_t byte = m.op(OpShiftLeftLogical, u64, {m.op(OpUConvert, u64, {word}), c32(2)});
        const uint32_t addr = m.op(OpIAdd, u64, {trace, m.op(OpIAdd, u64, {byte, c64(off)})});
        const uint32_t bit = m.op(OpShiftLeftLogical, u32, {c32(1), m.op(OpBitwiseAnd, u32, {idx32, c32(31)})});
        atomic_or(addr, bit);
    }

    void declare(uint32_t push, uint32_t member, bool physical) {
        if (!ptr_u32)
            ptr_u32 = m.t_ptr(PhysicalStorageBuffer, u32);
        if (!ptr_u64)
            ptr_u64 = m.t_ptr(PhysicalStorageBuffer, u64);
        if (!push_ptr)
            push_ptr = m.t_ptr(PushConstant, u64);
        // mark(off u64, index u32, mask u32, shift u32)
        {
            const uint32_t params[] = {u64, u32, u32, u32};
            const uint32_t ft = ft_mark ? ft_mark : m.t_fn(void_t, params, 4);
            fn_mark = m.id();
            const uint32_t off = m.id(), idx = m.id(), mask = m.id(), shift = m.id();
            m.op0(OpFunction, {void_t, fn_mark, 0, ft});
            m.op0(OpFunctionParameter, {u64, off});
            m.op0(OpFunctionParameter, {u32, idx});
            m.op0(OpFunctionParameter, {u32, mask});
            m.op0(OpFunctionParameter, {u32, shift});
            m.op0(OpLabel, {m.id()});
            guarded(push, member, [&](uint32_t trace) {
                const uint32_t i = m.op(OpBitwiseAnd, u32, {m.op(OpShiftRightLogical, u32, {idx, shift}), mask});
                const uint32_t word = m.op(OpShiftRightLogical, u32, {i, c32(5)});
                const uint32_t byte = m.op(OpShiftLeftLogical, u64, {m.op(OpUConvert, u64, {word}), c32(2)});
                const uint32_t addr = m.op(OpIAdd, u64, {trace, m.op(OpIAdd, u64, {byte, off})});
                const uint32_t bit = m.op(OpShiftLeftLogical, u32, {c32(1), m.op(OpBitwiseAnd, u32, {i, c32(31)})});
                atomic_or(addr, bit);
            });
            m.op0(OpReturn, {});
            m.op0(OpFunctionEnd, {});
        }
        // flag(): header flags |= 1
        {
            const uint32_t ft = ft_flag ? ft_flag : m.t_fn(void_t, nullptr, 0);
            fn_flag = m.id();
            m.op0(OpFunction, {void_t, fn_flag, 0, ft});
            m.op0(OpLabel, {m.id()});
            guarded(push, member, [&](uint32_t trace) {
                atomic_or(m.op(OpIAdd, u64, {trace, c64(offsetof(HeapTraceHeader, reserved))}), c32(1));
            });
            m.op0(OpReturn, {});
            m.op0(OpFunctionEnd, {});
        }
        if (!physical)
            return;
        // psb(address u64, writes u32)
        const uint32_t params[] = {u64, u32};
        const uint32_t ft = ft_psb ? ft_psb : m.t_fn(void_t, params, 2);
        fn_psb = m.id();
        const uint32_t address = m.id(), writes = m.id();
        m.op0(OpFunction, {void_t, fn_psb, 0, ft});
        m.op0(OpFunctionParameter, {u64, address});
        m.op0(OpFunctionParameter, {u32, writes});
        m.op0(OpLabel, {m.id()});
        guarded(push, member, [&](uint32_t trace) {
            const uint32_t aligned = MemAligned | (vulkan_model ? MemNonPrivatePointer : 0u);
            auto header = [&](uint64_t off) {
                const uint32_t ptr = m.op(OpConvertUToPtr, ptr_u64, {m.op(OpIAdd, u64, {trace, c64(off)})});
                return m.op(OpLoad, u64, {ptr, aligned, 8});
            };
            const uint32_t delta = m.op(OpISub, u64, {address, header(offsetof(HeapTraceHeader, heap_address))});
            const uint32_t inside =
                m.op(OpULessThan, bool_t, {delta, header(offsetof(HeapTraceHeader, heap_bytes))});
            const uint32_t heap = m.id(), other = m.id(), done = m.id();
            m.op0(OpSelectionMerge, {done, 0});
            m.op0(OpBranchConditional, {inside, heap, other});
            m.op0(OpLabel, {heap});
            {
                const uint32_t slot = m.op(OpUConvert, u32, {m.op(OpShiftRightLogical, u64, {delta, c32(5)})});
                set_bit(trace, L::kSlots, m.op(OpBitwiseAnd, u32, {slot, c32(L::kSlotBits - 1)}));
                m.op0(OpBranch, {done});
            }
            m.op0(OpLabel, {other});
            {
                const uint32_t page = m.op(OpUConvert, u32, {m.op(OpShiftRightLogical, u64, {address, c32(16)})});
                const uint32_t pi = m.op(OpBitwiseAnd, u32, {page, c32(L::kPageBits - 1)});
                const uint32_t w = m.op(OpINotEqual, bool_t, {writes, c32(0)});
                const uint32_t wr = m.id(), rd = m.id(), pd = m.id();
                m.op0(OpSelectionMerge, {pd, 0});
                m.op0(OpBranchConditional, {w, wr, rd});
                m.op0(OpLabel, {wr});
                set_bit(trace, L::kPageW, pi);
                m.op0(OpBranch, {pd});
                m.op0(OpLabel, {rd});
                set_bit(trace, L::kPageR, pi);
                m.op0(OpBranch, {pd});
                m.op0(OpLabel, {pd});
                m.op0(OpBranch, {done});
            }
            m.op0(OpLabel, {done});
        });
        m.op0(OpReturn, {});
        m.op0(OpFunctionEnd, {});
    }

    void emit(const Site& s, std::vector<uint32_t>& dst) {
        switch (s.kind) {
        case Site::Psb: {
            const uint32_t address = m.id();
            Module::put(dst, kOpConvertPtrToU, {u64, address, s.pointer});
            const uint32_t w = c32(s.writes ? 1 : 0);
            Module::put(dst, OpFunctionCall, {void_t, m.id(), fn_psb, address, w});
            if (s.bytes > 1 && (s.bytes > s.alignment || kHeapTraceSlotBytes % std::max(1u, s.alignment) != 0)) {
                const uint32_t last = m.id();
                Module::put(dst, OpIAdd, {u64, last, address, c64(s.bytes - 1)});
                Module::put(dst, OpFunctionCall, {void_t, m.id(), fn_psb, last, w});
            }
            break;
        }
        case Site::Mark: {
            uint32_t idx = s.index;
            if (s.index_type != u32) { // signed 32-bit: bitcast; other widths: truncate / extend
                const uint32_t v = m.id();
                Module::put(dst, s.index_type == 0 ? uint16_t(OpBitcast) : uint16_t(OpUConvert), {u32, v, s.index});
                idx = v;
            }
            Module::put(dst, OpFunctionCall, {void_t, m.id(), fn_mark, c64(s.off), idx, c32(s.mask), c32(s.shift)});
            break;
        }
        case Site::Flag:
            Module::put(dst, OpFunctionCall, {void_t, m.id(), fn_flag});
            break;
        default:
            break;
        }
    }
};

} // namespace

bool instrument_census(std::vector<uint32_t>& words, std::string& why) {
    const auto fail = [&](const char* message) {
        why = message;
        return false;
    };
    if (words.size() < 5 || words[0] != 0x07230203)
        return fail("invalid SPIR-V");
    const uint32_t bound = words[3];
    std::vector<uint32_t> physical_pointee(bound), value_type(bound), type_bytes(bound);
    std::vector<uint32_t> ptr_pointee(bound), ptr_sc(bound), elem_of(bound), image_dim(bound), image_sampled(bound);
    std::vector<uint32_t> var_type(bound), set_of(bound, ~0u), binding_of(bound, ~0u), int_width(bound);
    std::vector<uint32_t> result_type(bound), int_signed(bound);
    std::vector<size_t> offsets;
    uint32_t u32 = 0, u64 = 0, bool_type = 0, void_type = 0, push = 0, push_ptr_type = 0;
    size_t first_type = 0, first_fn = 0, memory_model_at = 0;
    bool physical = false, vulkan_model = false, entry_point = false, has_psb_cap = false, has_int64_cap = false;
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
        case OpCapability:
            has_psb_cap |= w[1] == kCapPhysicalStorageBufferAddresses;
            has_int64_cap |= w[1] == 11; // Int64
            break;
        case OpMemoryModel:
            memory_model_at = i;
            physical = w[1] == AddressingPhysicalStorageBuffer64;
            vulkan_model = w[2] == 3;
            break;
        case OpEntryPoint:
            if (entry_point)
                return fail("expected one shader entry point");
            entry_point = true;
            break;
        case OpDecorate:
            if (wc >= 4 && w[1] < bound && w[2] == kDecDescriptorSet)
                set_of[w[1]] = w[3];
            if (wc >= 4 && w[1] < bound && w[2] == kDecBinding)
                binding_of[w[1]] = w[3];
            break;
        case OpTypeVoid:
            void_type = w[1];
            break;
        case OpTypeBool:
            bool_type = w[1];
            break;
        case OpTypeInt:
            int_width.at(w[1]) = w[2];
            int_signed.at(w[1]) = w[3];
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
        case OpTypeImage:
            image_dim.at(w[1]) = w[3] + 1; // +1 so 0 means "not an image"
            image_sampled.at(w[1]) = w[7];
            break;
        case OpTypeArray:
        case OpTypeRuntimeArray:
            elem_of.at(w[1]) = w[2];
            break;
        case OpTypePointer:
            ptr_sc.at(w[1]) = w[2] + 1;
            ptr_pointee.at(w[1]) = w[3];
            if (w[2] == PushConstant)
                value_type.at(w[1]) = w[3];
            if (w[2] == PhysicalStorageBuffer)
                physical_pointee.at(w[1]) = w[3];
            break;
        case OpTypeUntypedPointerKHR:
            return fail("untyped pointers");
        case OpVariable:
            var_type.at(w[2]) = w[1];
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
        if ((op == OpConstant || op == OpSpecConstant || (first_fn && ir::spv_opt::has_result_id(op))) && wc >= 3 &&
            w[2] < bound)
            result_type.at(w[2]) = w[1];
        i += wc;
    }
    if (!entry_point || !first_fn)
        return fail("expected a shader body");
    if (!push || !u32)
        return fail("module lacks a push block or 32-bit integers");
    const uint32_t push_struct = value_type.at(push_ptr_type);

    // the variable classes: native heap words, native SSBO partition array, storage image / texel arrays
    auto image_array_kind = [&](uint32_t var) -> uint32_t { // 0 none, 1 storage image, 2 storage texel
        uint32_t t = ptr_pointee.at(var_type.at(var));
        while (t && elem_of.at(t))
            t = elem_of.at(t);
        if (!t || !image_dim.at(t) || image_sampled.at(t) != 2)
            return 0;
        return image_dim.at(t) == 5 + 1 ? 2 : 1; // Dim Buffer = 5
    };

    // a Mark site's index: u32 as is, signed 32-bit bitcast (index_type 0), other integer widths converted (the type)
    auto index_kind = [&](uint32_t id, uint32_t& kind) -> bool {
        const uint32_t t = id < bound ? result_type.at(id) : 0u;
        if (!t || !int_width.at(t))
            return false;
        kind = t == u32 ? u32 : (int_width.at(t) == 32 ? 0u : t);
        return true;
    };
    std::unordered_map<uint32_t, Chain> chains;  // access-chain results
    std::unordered_map<uint32_t, uint32_t> image_ptr_of; // loaded image value -> its pointer
    std::vector<Site> sites(offsets.size());
    uint32_t member = 0;
    size_t push_type_at = 0;
    for (size_t j = 0; j < offsets.size(); ++j) {
        const size_t i = offsets[j];
        const uint32_t* w = words.data() + i;
        const uint32_t wc = w[0] >> 16;
        const uint16_t op = uint16_t(w[0]);
        if (op == OpTypeStruct && w[1] == push_struct) {
            push_type_at = i;
            member = wc - 2;
        }
        if (op == OpMemberDecorate && w[1] == push_struct && w[3] == DecOffset && w[4] + 4 > L::kPushOffset)
            return fail("census push address overlaps the shader push layout");
        if (i < first_fn)
            continue;
        if ((op == OpAccessChain || op == ir::spv_opt::OpInBoundsAccessChain) && wc >= 4) {
            Chain c;
            const auto base = chains.find(w[3]);
            if (base != chains.end())
                c = base->second;
            else
                c.root = w[3];
            for (uint32_t k = 4; k < wc; ++k)
                c.indices.push_back(w[k]);
            chains[w[2]] = std::move(c);
            continue;
        }
        if (op == kOpCopyObject && wc >= 4) {
            if (const auto it = chains.find(w[3]); it != chains.end())
                chains[w[2]] = it->second;
            if (const auto it = image_ptr_of.find(w[3]); it != image_ptr_of.end())
                image_ptr_of[w[2]] = it->second;
            continue;
        }
        const bool atomic = op >= OpAtomicLoad && op <= OpAtomicXor;
        if (op == OpLoad && wc >= 4 && image_dim.at(w[1]))
            image_ptr_of[w[2]] = w[3];
        auto chain_of = [&](uint32_t ptr) -> const Chain* {
            const auto it = chains.find(ptr);
            return it == chains.end() ? nullptr : &it->second;
        };
        if (op == kOpImageWrite || (op == kOpImageTexelPointer && wc >= 6)) {
            const uint32_t ptr = op == kOpImageWrite ? (image_ptr_of.count(w[1]) ? image_ptr_of[w[1]] : 0u) : w[3];
            const Chain* c = ptr ? chain_of(ptr) : nullptr;
            const uint32_t kind = c && !c->indices.empty() ? image_array_kind(c->root) : 0u;
            uint32_t it = 0;
            if (kind && index_kind(c->indices[0], it))
                sites[j] = {Site::Mark, 0, 0, 0, true, kind == 2 ? L::kTexW : L::kImgW,
                            (kind == 2 ? L::kTexBits : L::kImgBits) - 1u, c->indices[0], 0, it};
            else
                sites[j].kind = Site::Flag;
            continue;
        }
        if (op == kOpCopyMemory || op == kOpCopyMemorySized) {
            sites[j].kind = Site::Flag;
            continue;
        }
        if (op != OpLoad && op != OpStore && !atomic)
            continue;
        const bool no_result = op == OpStore || op == OpAtomicStore;
        const uint32_t pointer = w[no_result ? 1 : 3];
        const bool writes = op != OpLoad && op != OpAtomicLoad;
        // physical (translated) access
        if (const uint32_t pt = value_type.at(pointer); pt && physical_pointee.at(pt)) {
            const uint32_t data_type = physical_pointee.at(pt);
            const uint32_t bytes = type_bytes.at(data_type);
            if (!bytes) {
                if (writes)
                    sites[j].kind = Site::Flag;
                continue;
            }
            const uint32_t mask = no_result ? 3 : 4;
            const uint32_t alignment = atomic ? bytes : (wc > mask + 1 && (w[mask] & MemAligned) ? w[mask + 1] : 1);
            sites[j] = {Site::Psb, pointer, bytes, alignment, writes, 0, 0, 0, 0};
            continue;
        }
        const Chain* c = chain_of(pointer);
        uint32_t it = 0;
        if (c && set_of.at(c->root) == 3 && binding_of.at(c->root) == 4 && c->indices.size() >= 2) {
            if (!writes && index_kind(c->indices[1], it))
                sites[j] = {Site::Mark, 0, 0, 0, false, L::kSlots, L::kSlotBits - 1u, c->indices[1], 3, it};
            else if (writes)
                sites[j].kind = Site::Flag;
            continue;
        }
        if (c && set_of.at(c->root) == 3 && binding_of.at(c->root) == 0 && !c->indices.empty()) {
            if (index_kind(c->indices[0], it))
                sites[j] = {Site::Mark, 0, 0, 0, writes, writes ? L::kSsboW : L::kSsboR, L::kSsboBits - 1u,
                            c->indices[0], 0, it};
            else if (writes)
                sites[j].kind = Site::Flag;
            continue;
        }
        if (!writes)
            continue;
        // a store / atomic through anything else: only private, function, workgroup, output or push memory is
        // the shader's own
        uint32_t sc = 0;
        if (c)
            sc = ptr_sc.at(var_type.at(c->root));
        else if (const uint32_t vt = var_type.at(pointer))
            sc = ptr_sc.at(vt);
        const uint32_t s = sc ? sc - 1 : ~0u;
        if (!(s == Function || s == Private || s == Workgroup || s == spv::Output || s == 5402 /* TaskPayload */))
            sites[j].kind = Site::Flag;
    }
    if (!push_type_at)
        return fail("missing shader push layout");

    CensusModule cm;
    cm.m.bound = bound;
    cm.u32 = u32;
    const bool add_u64 = !u64;
    if (add_u64) // declared as the module's first type (the push block references it)
        u64 = cm.m.id();
    cm.u64 = u64;
    cm.vulkan_model = vulkan_model;
    for (const size_t i : offsets) {
        if (i >= first_fn)
            break;
        const uint32_t* w = words.data() + i;
        const uint16_t op = uint16_t(w[0]);
        if (op == OpTypePointer && w[2] == PhysicalStorageBuffer && w[3] == u32)
            cm.ptr_u32 = w[1];
        if (op == OpTypePointer && w[2] == PhysicalStorageBuffer && w[3] == u64)
            cm.ptr_u64 = w[1];
        if (op == OpTypePointer && w[2] == PushConstant && w[3] == u64)
            cm.push_ptr = w[1];
        if (op == OpTypeFunction && void_type && w[2] == void_type) {
            const uint32_t n = (w[0] >> 16) - 3;
            if (n == 0)
                cm.ft_flag = w[1];
            if (n == 2 && w[3] == u64 && w[4] == u32)
                cm.ft_psb = w[1];
            if (n == 4 && w[3] == u64 && w[4] == u32 && w[5] == u32 && w[6] == u32)
                cm.ft_mark = w[1];
        }
    }
    cm.bool_t = bool_type ? bool_type : cm.m.t_bool();
    cm.void_t = void_type ? void_type : cm.m.t_void();
    cm.declare(push, member, physical);

    std::vector<uint32_t> dst(words.begin(), words.begin() + 5);
    dst.reserve(words.size() + cm.m.code.size() + 64);
    if (!has_psb_cap)
        Module::put(dst, OpCapability, {kCapPhysicalStorageBufferAddresses});
    if (add_u64 && !has_int64_cap)
        Module::put(dst, OpCapability, {11u});
    size_t body_at = 0;
    for (size_t j = 0; j < offsets.size(); ++j) {
        const size_t i = offsets[j];
        const uint32_t wc = words[i] >> 16;
        if (i == first_type) {
            Module::put(dst, OpMemberDecorate, {push_struct, member, DecOffset, L::kPushOffset});
            if (add_u64)
                Module::put(dst, OpTypeInt, {u64, 64u, 0u});
        }
        if (i == first_fn)
            body_at = dst.size();
        if (sites[j].kind != Site::None)
            cm.emit(sites[j], dst);
        if (i == memory_model_at && !physical) { // Logical -> PhysicalStorageBuffer64 (same memory model)
            Module::put(dst, OpMemoryModel, {AddressingPhysicalStorageBuffer64, words[i + 2]});
            continue;
        }
        if (i == push_type_at) {
            dst.push_back(((wc + 1) << 16) | OpTypeStruct);
            dst.insert(dst.end(), words.begin() + i + 1, words.begin() + i + wc);
            dst.push_back(u64);
        } else {
            dst.insert(dst.end(), words.begin() + i, words.begin() + i + wc);
        }
    }
    dst.insert(dst.begin() + body_at, cm.m.globals.begin(), cm.m.globals.end());
    dst.insert(dst.end(), cm.m.code.begin(), cm.m.code.end());
    dst[3] = cm.m.bound;
    words = std::move(dst);
    return true;
}

} // namespace xlat
