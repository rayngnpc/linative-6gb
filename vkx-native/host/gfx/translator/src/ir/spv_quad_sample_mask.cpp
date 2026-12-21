#include "xlat/translator.h"

#include "../spirv.h"
#include "xlat/native_buffer_abi.h"

#include <optional>

namespace xlat {
namespace {

using namespace spv;

constexpr uint32_t kDemoteCapability = 5379, kSampleMask = 20, kEarlyFragmentTests = 9;
constexpr uint16_t kDemote = 5380, kConvertFToU = 109, kInBoundsAccessChain = 66, kTypeMatrix = 24;
constexpr std::string_view kDemoteExtension = "SPV_EXT_demote_to_helper_invocation";
constexpr uint32_t kMaskOffset = native_buf::kQuadSampleMaskPushOffset;

using Inst = std::span<const uint32_t>;
uint16_t opcode(Inst i) {
    return uint16_t(i.front());
}

struct InterfaceValue {
    uint32_t var = 0, type = 0;
    std::optional<uint32_t> member;
};

struct PushRead {
    uint32_t type = 0, member = 0;
    std::optional<uint32_t> element;
};

struct MaskPointer {
    enum { block, array, element } kind;
    uint32_t index = 0;
};

struct Injector {
    std::span<const uint32_t> words;
    std::string& err;
    Module add;
    std::unordered_map<uint32_t, Inst> defs;
    std::vector<Inst> vars, annots;
    std::vector<uint32_t> interface;
    std::unordered_map<uint32_t, MaskPointer> mask_pointers;
    std::unordered_map<uint32_t, uint32_t> index_types;
    Inst entry, push, push_ptr, push_struct;
    InterfaceValue coord, in_mask, out_mask;
    PushRead low, high;
    size_t extensions = 0, declarations = 0, functions = 0, body = 0;
    uint32_t entry_label = 0, merge = 0, u32 = 0, pixel_mask_var = 0;
    uint32_t push_var = 0, new_push_struct = 0, added_push_u32s = 0;
    bool demote_cap = false, demote_ext = false;

    Injector(std::span<const uint32_t> words, std::string& err) : words(words), err(err) {}

    bool fail(const char* why) {
        err = why;
        return false;
    }

    Inst inst(size_t i) const { return words.subspan(i, words[i] >> 16); }

    Inst def(uint32_t id) const {
        const auto it = defs.find(id);
        return it == defs.end() ? Inst{} : it->second;
    }

    std::optional<uint32_t> decoration(uint32_t type, std::optional<uint32_t> member, uint32_t dec) const {
        for (Inst a : annots) {
            if (a[1] != type)
                continue;
            const size_t d = member ? 3 : 2;
            if (opcode(a) == (member ? OpMemberDecorate : OpDecorate) && (!member || a[2] == *member) && a[d] == dec)
                return a.size() > d + 1 ? a[d + 1] : 0;
        }
        return {};
    }

    bool scan() {
        if (words.size() < 5 || words[0] != 0x07230203u || words[3] == 0 || words[3] >= 0x3fffffu)
            return fail("invalid SPIR-V header");
        add.bound = words[3];
        extensions = 5;
        bool entry_function = false;
        for (size_t i = 5; i < words.size();) {
            const size_t wc = words[i] >> 16;
            if (!wc || wc > words.size() - i)
                return fail("malformed SPIR-V instruction stream");
            const Inst a = inst(i);
            const uint16_t op = opcode(a);
            if (!functions && ((op >= OpTypeVoid && op <= 39) || op == OpTypeUntypedPointerKHR) && !declarations)
                declarations = i;
            switch (op) {
            case OpCapability:
                if (wc != 2)
                    return fail("malformed SPIR-V capability");
                demote_cap |= a[1] == kDemoteCapability;
                extensions = i + wc;
                break;
            case OpExtension:
                if (wc == 1)
                    return fail("malformed SPIR-V extension");
                demote_ext |= string_operand(a, 1) == kDemoteExtension;
                break;
            case OpEntryPoint:
                if (wc < 4 || !entry.empty() || a[1] != ModelFragment || string_operand(a, 3) != "main")
                    return fail("expected a single fragment entry point named main");
                entry = a;
                break;
            case OpDecorate:
            case OpMemberDecorate:
                if (wc < (op == OpDecorate ? 3u : 4u))
                    return fail("malformed SPIR-V decoration");
                annots.push_back(a);
                break;
            case 74: // OpGroupDecorate
            case 75: // OpGroupMemberDecorate
                return fail("grouped SPIR-V decorations are unsupported");
            case OpTypeBool:
            case OpTypeInt:
            case OpTypeFloat:
            case OpTypeVector:
            case kTypeMatrix:
            case OpTypeArray:
            case OpTypeStruct:
            case OpTypePointer:
                if (wc < (op == OpTypeBool || op == OpTypeStruct ? 2u : op == OpTypeFloat ? 3u : 4u))
                    return fail("malformed SPIR-V type declaration");
                defs.emplace(a[1], a);
                break;
            case OpConstant:
                if (wc < 4)
                    return fail("malformed SPIR-V constant");
                defs.emplace(a[2], a);
                break;
            case OpUntypedVariableKHR:
            case OpVariable:
                if (wc < 4)
                    return fail("malformed SPIR-V variable");
                if (!functions) {
                    if (op == OpUntypedVariableKHR && a[3] == PushConstant)
                        return fail("untyped push-constant variable");
                    if (op == OpVariable) {
                        vars.push_back(a);
                        defs.emplace(a[2], a);
                    }
                }
                break;
            case OpFunction:
                if (wc != 5 || entry.empty())
                    return fail("malformed SPIR-V function");
                if (!functions)
                    functions = i;
                entry_function = a[2] == entry[2];
                break;
            case OpLabel:
                if (wc != 2)
                    return fail("malformed SPIR-V label");
                if (entry_function && !body) {
                    entry_label = a[1];
                    body = i + wc;
                }
                break;
            default:
                break;
            }
            i += wc;
        }
        if (!declarations || !body || body == words.size())
            return fail("missing SPIR-V declarations or entry block");
        // Debug instructions can precede or separate function variables. The original entry block is the only
        // place those variables can be declared, so keep its prefix through the last declaration.
        for (size_t i = body; i < words.size();) {
            const Inst a = inst(i);
            const auto op = opcode(a);
            if (op == OpLabel || op == OpFunctionEnd)
                break;
            i += a.size();
            if (op == OpVariable)
                body = i;
        }
        if (body == words.size())
            return fail("missing fragment entry block body");
        const size_t interface_start = 3 + string_operand(entry, 3).size() / 4 + 1;
        interface.assign(entry.begin() + interface_start, entry.end());
        return true;
    }

    static std::string_view string_operand(Inst a, size_t start) {
        const auto* p = reinterpret_cast<const char*>(a.data() + start);
        const auto* end = static_cast<const char*>(std::memchr(p, 0, (a.size() - start) * 4));
        return end ? std::string_view(p, end) : std::string_view{};
    }

    uint32_t type(uint16_t op, std::initializer_list<uint32_t> operands) {
        uint32_t found = 0;
        for (const auto& [id, a] : defs)
            if (opcode(a) == op && std::ranges::equal(a.subspan(2), operands) && (!found || id < found))
                found = id;
        return found ? found : add.intern(op, operands);
    }

    uint32_t ptr(uint32_t storage, uint32_t pointee) { return type(OpTypePointer, {storage, pointee}); }
    uint32_t c(uint32_t value) { return add.intern(OpConstant, {u32, value}, true); }

    bool is_int(uint32_t id, uint32_t width) const {
        const Inst t = def(id);
        return !t.empty() && opcode(t) == OpTypeInt && t[2] == width;
    }

    std::optional<uint32_t> literal(uint32_t id) const {
        const Inst a = def(id);
        if (a.empty() || opcode(a) != OpConstant || (a.size() != 4 && (a.size() != 5 || a[4])))
            return {};
        return a[3];
    }

    // Scalar layout byte extent for a potentially overlapping member. Matrix layout is specified on its struct member.
    std::optional<uint64_t> extent(uint32_t id, uint32_t owner, uint32_t member, unsigned depth = 0) const {
        const Inst t = def(id);
        if (t.empty() || depth == 32)
            return {};
        switch (opcode(t)) {
        case OpTypeInt:
        case OpTypeFloat:
            return t[2] / 8;
        case OpTypePointer:
            if (t[2] == PhysicalStorageBuffer)
                return 8;
            return {};
        case OpTypeVector: {
            const auto size = extent(t[2], owner, member, depth + 1);
            return size ? std::optional(*size * t[3]) : std::nullopt;
        }
        case kTypeMatrix: {
            const Inst column = def(t[2]);
            const auto stride = decoration(owner, member, 7 /* MatrixStride */);
            if (column.empty() || opcode(column) != OpTypeVector || !stride)
                return {};
            const bool row = decoration(owner, member, 4 /* RowMajor */).has_value();
            const auto scalar = extent(column[2], owner, member, depth + 1);
            const uint32_t majors = row ? column[3] : t[3], minors = row ? t[3] : column[3];
            return scalar && majors ? std::optional(uint64_t(*stride) * (majors - 1) + *scalar * minors) : std::nullopt;
        }
        case OpTypeArray: {
            const auto stride = decoration(id, {}, DecArrayStride), count = literal(t[3]);
            const auto size = extent(t[2], owner, member, depth + 1);
            return stride && count && *count && size ? std::optional(uint64_t(*stride) * (*count - 1) + *size)
                                                     : std::nullopt;
        }
        case OpTypeStruct: {
            uint64_t end = 0;
            for (uint32_t m = 0; m < t.size() - 2; ++m) {
                const auto offset = decoration(id, m, DecOffset);
                const auto size = extent(t[m + 2], id, m, depth + 1);
                if (!offset || !size)
                    return {};
                end = std::max(end, *offset + *size);
            }
            return end;
        }
        default:
            return {};
        }
    }

    bool locate_vars() {
        for (Inst v : vars) {
            const bool is_push = v[3] == PushConstant;
            if (!is_push && (v[3] != spv::Input && v[3] != spv::Output))
                continue;
            if (!is_push && std::ranges::find(interface, v[2]) == interface.end())
                continue;
            const Inst p = def(v[1]);
            if (p.empty() || opcode(p) != OpTypePointer || p[2] != v[3])
                return fail("invalid fragment interface or push pointer type");
            const Inst t = def(p[3]);
            if (is_push) {
                if (!push.empty() || t.empty() || opcode(t) != OpTypeStruct || !decoration(t[1], {}, DecBlock))
                    return fail("expected one Block-decorated push-constant struct");
                push = v;
                push_ptr = p;
                push_struct = t;
                push_var = v[2];
                continue;
            }
            auto register_builtin = [&](uint32_t builtin, uint32_t value_type, std::optional<uint32_t> member) {
                InterfaceValue* dst = nullptr;
                if (builtin == BuiltInFragCoord && v[3] == spv::Input)
                    dst = &coord;
                if (builtin == kSampleMask)
                    dst = v[3] == spv::Input ? &in_mask : &out_mask;
                if (!dst)
                    return true;
                if (dst->var)
                    return fail("duplicate fragment built-in");
                *dst = {v[2], value_type, member};
                return true;
            };
            if (const auto builtin = decoration(v[2], {}, DecBuiltIn); builtin && !register_builtin(*builtin, p[3], {}))
                return false;
            if (!t.empty() && opcode(t) == OpTypeStruct)
                for (uint32_t m = 0; m < t.size() - 2; ++m)
                    if (const auto builtin = decoration(t[1], m, DecBuiltIn);
                        builtin && !register_builtin(*builtin, t[m + 2], m))
                        return false;
        }
        return true;
    }

    bool locate_push_reads() {
        for (uint32_t m = 0; !push.empty() && m < push_struct.size() - 2; ++m) {
            const uint32_t id = push_struct[m + 2];
            const auto offset = decoration(push_struct[1], m, DecOffset);
            if (!offset)
                return fail("push-constant member has no Offset decoration");
            if (*offset >= kMaskOffset + 8)
                continue;
            const auto size = extent(id, push_struct[1], m);
            if (!size)
                return fail("cannot determine a push-constant member's extent");
            if (*offset + *size <= kMaskOffset)
                continue;
            if (*offset == kMaskOffset && is_int(id, 64)) {
                low = {id, m, {}};
                continue;
            }
            const Inst t = def(id);
            if (*offset == kMaskOffset && opcode(t) == OpTypeVector && t[3] == 2 && is_int(t[2], 32)) {
                low = {id, m, {}};
                continue;
            }
            if (is_int(id, 32) && (*offset == kMaskOffset || *offset == kMaskOffset + 4)) {
                (*offset == kMaskOffset ? low : high) = {id, m, {}};
                continue;
            }
            if (opcode(t) == OpTypeArray && *offset <= kMaskOffset && (kMaskOffset - *offset) % 4 == 0 &&
                is_int(t[2], 32) && decoration(id, {}, DecArrayStride) == 4 && *offset + *size >= kMaskOffset + 8) {
                const uint32_t index = (kMaskOffset - *offset) / 4;
                low = {t[2], m, index};
                high = {t[2], m, index + 1};
                continue;
            }
            return fail("unsupported push-constant member overlaps the quad sample mask");
        }
        if (low.type && (high.type || !is_int(low.type, 32)))
            return true;

        const uint32_t members = push.empty() ? 0 : uint32_t(push_struct.size() - 2);
        std::vector<uint32_t> add_offsets;
        if (!low.type) {
            low = {u32, members + uint32_t(add_offsets.size()), {}};
            add_offsets.push_back(kMaskOffset);
        }
        if (!high.type) {
            high = {u32, members + uint32_t(add_offsets.size()), {}};
            add_offsets.push_back(kMaskOffset + 4);
        }
        added_push_u32s = uint32_t(add_offsets.size());
        if (push.empty()) {
            new_push_struct = add.intern(OpTypeStruct, {u32, u32});
            add.decorate(new_push_struct, DecBlock);
            push_var = add.variable(ptr(PushConstant, new_push_struct), PushConstant);
        } else {
            // Clone the struct and retarget only its PushConstant pointer. Other storage classes keep the original
            // type, and existing member access chains keep their indices and result pointer types.
            new_push_struct = add.id();
            for (Inst a : annots) {
                if (a[1] != push_struct[1])
                    continue;
                const size_t start = add.annots.size();
                add.annots.insert(add.annots.end(), a.begin(), a.end());
                add.annots[start + 1] = new_push_struct;
            }
        }
        for (uint32_t k = 0; k < added_push_u32s; ++k)
            add.member_decorate(new_push_struct, members + k, DecOffset, {add_offsets[k]});
        return true;
    }

    void add_interface(uint32_t var) {
        if (std::ranges::find(interface, var) == interface.end())
            interface.push_back(var);
    }

    uint32_t builtin_var(uint32_t ty, uint32_t storage, uint32_t builtin) {
        const uint32_t v = add.variable(ptr(storage, ty), storage);
        add.decorate(v, DecBuiltIn, {builtin});
        add_interface(v);
        return v;
    }

    uint32_t access(const InterfaceValue& value, uint32_t storage, uint32_t ty, std::optional<uint32_t> element = {}) {
        if (value.member && element)
            return add.op(OpAccessChain, ptr(storage, ty), {value.var, c(*value.member), c(*element)});
        if (value.member || element)
            return add.op(OpAccessChain, ptr(storage, ty), {value.var, c(value.member ? *value.member : *element)});
        return value.var;
    }

    uint32_t as_type(uint32_t ty, uint32_t value, uint32_t from) {
        return ty == from ? value : add.op(OpBitcast, ty, {value});
    }

    uint32_t read_push(const PushRead& read) {
        InterfaceValue v{push_var, read.type, read.member};
        return add.op(OpLoad, read.type, {access(v, PushConstant, read.type, read.element)});
    }

    uint32_t mask_element(const InterfaceValue& mask) const {
        const Inst t = def(mask.type);
        return !t.empty() && opcode(t) == OpTypeArray && is_int(t[2], 32) ? t[2] : 0;
    }

    bool emit_prologue() {
        if (!demote_cap)
            add.capability(kDemoteCapability);
        if (words[1] < 0x00010600u && !demote_ext)
            add.extension(kDemoteExtension);
        if (words[1] >= 0x00010400u)
            add_interface(push_var);
        const uint32_t f32 = type(OpTypeFloat, {32});
        if (!coord.var) {
            coord.type = type(OpTypeVector, {f32, 4});
            coord.var = builtin_var(coord.type, spv::Input, BuiltInFragCoord);
        } else {
            const Inst t = def(coord.type);
            if (t.empty() || opcode(t) != OpTypeVector || t[2] != f32 || t[3] != 4)
                return fail("FragCoord must be a four-component float32 vector");
        }

        const bool intersect_stores = out_mask.var != 0;
        const uint32_t in_element = in_mask.var ? mask_element(in_mask) : u32;
        const uint32_t out_element = intersect_stores ? mask_element(out_mask) : u32;
        if (!in_element || !out_element)
            return fail("SampleMask must be a 32-bit integer array");
        if (!in_mask.var) {
            in_mask.type = add.intern(OpTypeArray, {u32, c(1)});
            in_mask.var = builtin_var(in_mask.type, spv::Input, kSampleMask);
            add.decorate(in_mask.var, DecFlat);
        } else if (in_mask.member) {
            const uint32_t structure = def(def(in_mask.var)[1])[3];
            if (!decoration(structure, in_mask.member, DecFlat))
                add.member_decorate(structure, *in_mask.member, DecFlat);
        } else if (!decoration(in_mask.var, {}, DecFlat)) {
            add.decorate(in_mask.var, DecFlat);
        }
        if (!intersect_stores) {
            out_mask.type = add.intern(OpTypeArray, {u32, c(1)});
            out_mask.var = builtin_var(out_mask.type, spv::Output, kSampleMask);
        }

        const uint32_t fc = add.op(OpLoad, coord.type, {access(coord, spv::Input, coord.type)});
        auto parity = [&](uint32_t axis) {
            const uint32_t f = add.op(OpCompositeExtract, f32, {fc, axis});
            const uint32_t u = add.op(kConvertFToU, u32, {f});
            return add.op(OpBitwiseAnd, u32, {u, c(1)});
        };
        const uint32_t px = parity(0), py = parity(1);
        const uint32_t lo = read_push(low);
        uint32_t shifted;
        if (is_int(low.type, 64)) {
            const uint32_t row = add.op(OpShiftLeftLogical, u32, {py, c(1)});
            const uint32_t lane = add.op(OpBitwiseOr, u32, {px, row});
            const uint32_t shift = add.op(OpShiftLeftLogical, u32, {lane, c(4)});
            shifted = add.op(OpUConvert, u32, {add.op(OpShiftRightLogical, low.type, {lo, shift})});
        } else {
            uint32_t lo32, hi32;
            if (high.type) {
                lo32 = as_type(u32, lo, low.type);
                hi32 = as_type(u32, read_push(high), high.type);
            } else {
                const uint32_t elem = def(low.type)[2];
                lo32 = as_type(u32, add.op(OpCompositeExtract, elem, {lo, 0}), elem);
                hi32 = as_type(u32, add.op(OpCompositeExtract, elem, {lo, 1}), elem);
            }
            const uint32_t bottom = add.op(OpINotEqual, type(OpTypeBool, {}), {py, c(0)});
            const uint32_t row = add.op(OpSelect, u32, {bottom, hi32, lo32});
            const uint32_t shift = add.op(OpShiftLeftLogical, u32, {px, c(4)});
            shifted = add.op(OpShiftRightLogical, u32, {row, shift});
        }
        const uint32_t pixel_mask = add.op(OpBitwiseAnd, u32, {shifted, c(0xffff)});
        const uint32_t sm = add.op(OpLoad, in_element, {access(in_mask, spv::Input, in_element, 0)});
        const uint32_t live = add.op(OpBitwiseAnd, u32, {pixel_mask, as_type(u32, sm, in_element)});
        const uint32_t keep = add.op(OpINotEqual, type(OpTypeBool, {}), {live, c(0)});
        const uint32_t kill = add.id();
        merge = add.id();
        add.op0(OpSelectionMerge, {merge, 0});
        add.op0(OpBranchConditional, {keep, merge, kill});
        add.label(kill);
        add.op0(kDemote, {});
        add.op0(OpBranch, {merge});
        add.label(merge);
        add.op0(OpStore, {access(out_mask, spv::Output, out_element, 0), as_type(out_element, pixel_mask, u32)});
        if (intersect_stores) {
            // A shader can write SampleMask from called functions as well as directly from main.
            pixel_mask_var = add.variable(ptr(Private, u32), Private);
            if (words[1] >= 0x00010400u)
                add_interface(pixel_mask_var);
            add.op0(OpStore, {pixel_mask_var, pixel_mask});
            mask_pointers.emplace(out_mask.var, MaskPointer{out_mask.member ? MaskPointer::block : MaskPointer::array});
        }
        return true;
    }

    bool rewrite_mask_store(Inst a, std::vector<uint32_t>& out) {
        const MaskPointer p = mask_pointers.at(a[1]);
        if (p.kind == MaskPointer::block)
            return fail("whole interface block store containing SampleMask");
        const uint32_t elem = mask_element(out_mask);
        if (p.kind == MaskPointer::element && literal(p.index).value_or(0) != 0) {
            out.insert(out.end(), a.begin(), a.end());
            return true;
        }
        const uint32_t orig = p.kind == MaskPointer::element ? a[2] : add.op(OpCompositeExtract, elem, {a[2], 0});
        const uint32_t mask = add.op(OpLoad, u32, {pixel_mask_var});
        uint32_t masked = add.op(OpBitwiseAnd, elem, {orig, as_type(elem, mask, u32)});
        if (p.kind == MaskPointer::element && !literal(p.index)) {
            const auto it = index_types.find(p.index);
            if (it == index_types.end() || !is_int(it->second, 32))
                return fail("unsupported dynamic SampleMask array index");
            const uint32_t zero = add.intern(OpConstant, {it->second, 0}, true);
            const uint32_t first = add.op(OpIEqual, type(OpTypeBool, {}), {p.index, zero});
            masked = add.op(OpSelect, elem, {first, masked, orig});
        }
        if (p.kind == MaskPointer::array)
            masked = add.op(82 /* OpCompositeInsert */, out_mask.type, {masked, a[2], 0});
        out.insert(out.end(), add.code.begin(), add.code.end());
        add.code.clear();
        const size_t start = out.size();
        out.insert(out.end(), a.begin(), a.end());
        out[start + 2] = masked;
        return true;
    }

    bool track_mask_pointer(Inst a) {
        const uint16_t op = opcode(a);
        // Only integer results can be dynamic indices. Declarations' ids are unique in a valid module.
        if (a.size() >= 3 && is_int(a[1], 32))
            index_types.emplace(a[2], a[1]);
        if ((op == OpAccessChain || op == kInBoundsAccessChain || op == OpCopyObject) && a.size() >= 4) {
            const auto found = mask_pointers.find(a[3]);
            if (found == mask_pointers.end())
                return true;
            MaskPointer p = found->second;
            size_t idx = 4;
            if (op != OpCopyObject && p.kind == MaskPointer::block && idx < a.size()) {
                if (literal(a[idx++]) != out_mask.member)
                    return true;
                p.kind = MaskPointer::array;
            }
            if (op != OpCopyObject && p.kind == MaskPointer::array && idx < a.size())
                p = {MaskPointer::element, a[idx++]};
            if (idx != a.size())
                return fail("unsupported SampleMask pointer access");
            mask_pointers.emplace(a[2], p);
        }
        size_t first = a.size();
        switch (op) {
        case OpFunctionCall:
            first = 4;
            break;
        case 63: // OpCopyMemory
        case 64: // OpCopyMemorySized
            first = 1;
            break;
        case OpPhi:
        case OpSelect:
            first = 3;
            break;
        default:
            break;
        }
        for (size_t i = first; i < a.size(); ++i)
            if (mask_pointers.contains(a[i]))
                return fail("unsupported indirect SampleMask pointer use");
        return true;
    }

    bool rewrite(std::vector<uint32_t>& result) {
        u32 = type(OpTypeInt, {32, 0});
        if (!locate_vars() || !locate_push_reads() || !emit_prologue())
            return false;
        const bool clone_push = new_push_struct && !push.empty();
        // The clone is declared at the original pointer declaration. Make uint32 available there even if the
        // original shader declared it later or had no uint32 type.
        const Inst existing_u32 = def(u32);
        const bool move_new_u32 = clone_push && existing_u32.empty();
        const bool move_existing_u32 = clone_push && !existing_u32.empty() && existing_u32.data() > push_ptr.data();
        const std::vector<uint32_t> prologue = std::move(add.code);
        std::vector<uint32_t> out(words.begin(), words.begin() + 5), code;
        out.reserve(words.size() + prologue.size() + add.globals.size() + add.annots.size());
        code.reserve(words.size() - functions + prologue.size());
        bool in_entry = false;
        for (size_t i = 5; i < words.size();) {
            const Inst a = inst(i);
            if (i == extensions) {
                out.insert(out.end(), add.caps.begin(), add.caps.end());
                out.insert(out.end(), add.exts.begin(), add.exts.end());
            }
            if (i == declarations) {
                out.insert(out.end(), add.annots.begin(), add.annots.end());
                if (move_new_u32 || move_existing_u32)
                    Module::put(out, OpTypeInt, {u32, 32, 0});
            }
            if (i == body)
                code.insert(code.end(), prologue.begin(), prologue.end());
            i += a.size();
            const uint16_t op = opcode(a);
            if (move_existing_u32 && a.data() == existing_u32.data())
                continue;
            if (op == OpExecutionMode && a.size() >= 3 && a[1] == entry[2] && a[2] == kEarlyFragmentTests)
                continue;
            if (op == OpEntryPoint) {
                const size_t count = 3 + string_operand(a, 3).size() / 4 + 1;
                out.push_back(uint32_t(count + interface.size()) << 16 | OpEntryPoint);
                out.insert(out.end(), a.begin() + 1, a.begin() + count);
                out.insert(out.end(), interface.begin(), interface.end());
                continue;
            }
            if (clone_push && a.data() == push_ptr.data()) {
                out.push_back(uint32_t(push_struct.size() + added_push_u32s) << 16 | OpTypeStruct);
                out.push_back(new_push_struct);
                out.insert(out.end(), push_struct.begin() + 2, push_struct.end());
                out.insert(out.end(), added_push_u32s, u32);
                Module::put(out, OpTypePointer, {push_ptr[1], PushConstant, new_push_struct});
                continue;
            }
            if (a.data() < words.data() + functions) {
                out.insert(out.end(), a.begin(), a.end());
                continue;
            }
            if (op == OpFunction)
                in_entry = a[2] == entry[2];
            if (clone_push && op == OpLoad && a.size() >= 4 && a[3] == push_var && a[1] == push_struct[1]) {
                // Keep whole-block loads compatible with existing consumers of the original struct type.
                const uint32_t loaded = add.op(OpLoad, new_push_struct, a.data() + 3, a.size() - 3);
                std::vector<uint32_t> construct{a[1], a[2]};
                for (uint32_t m = 0; m < push_struct.size() - 2; ++m)
                    construct.push_back(add.op(OpCompositeExtract, push_struct[m + 2], {loaded, m}));
                Module::put(add.code, OpCompositeConstruct, construct.data(), construct.size());
                code.insert(code.end(), add.code.begin(), add.code.end());
                add.code.clear();
                continue;
            }
            if (op == OpStore && a.size() < 3)
                return fail("malformed SPIR-V store");
            if (pixel_mask_var && !track_mask_pointer(a))
                return false;
            if (pixel_mask_var && op == OpStore && mask_pointers.contains(a[1])) {
                if (!rewrite_mask_store(a, code))
                    return false;
                continue;
            }
            const size_t start = code.size();
            code.insert(code.end(), a.begin(), a.end());
            if (in_entry && op == OpPhi)
                for (size_t p = 4; p < a.size(); p += 2)
                    if (a[p] == entry_label)
                        code[start + p] = merge;
        }
        if (add.bound > 0x3fffffu)
            return fail("quad sample mask prologue exceeds the SPIR-V ID limit");
        out[3] = add.bound;
        const size_t skip = move_new_u32 ? 4 : 0;
        out.insert(out.end(), add.globals.begin() + skip, add.globals.end());
        out.insert(out.end(), code.begin(), code.end());
        result.swap(out);
        return true;
    }
};

} // namespace

bool inject_quad_sample_mask_prologue(std::vector<uint32_t>& spirv, std::string& err) {
    err.clear();
    Injector injector(spirv, err);
    return injector.scan() && injector.rewrite(spirv);
}

} // namespace xlat
