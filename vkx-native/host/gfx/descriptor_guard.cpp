#include "gfx/descriptor_guard.h"
#include "gfx/translator/src/spirv.h"

#include <unordered_map>

namespace host::gfx {
namespace {
using namespace xlat::spv;
using Words = std::vector<uint32_t>;
using Guard = DescriptorGuard;
constexpr uint16_t kInBoundsAccessChain = 66, kArrayLength = 68;
struct Id {
    uint32_t set = ~0u, binding = ~0u, type = 0, target = 0;
    bool array = false, nonuniform = false;
};

int partition(const Id &var) {
    if (var.set == 0 && var.binding == 0)
        return Guard::Image;
    if (var.set == 1 && var.binding == 0)
        return Guard::Sampler;
    if (var.set == 2 && var.binding >= 7 && var.binding <= 9)
        return Guard::Storage + var.binding - 7;
    if (var.set == 3 && var.binding < 4) {
        constexpr int native[] = {Guard::Storage, Guard::Uniform, Guard::UniformTexel, Guard::StorageTexel};
        return native[var.binding];
    }
    return -1;
}
} // namespace

bool instrument_descriptors(const Words &code, const DescriptorGuard &options, Words &replacement, std::string &why) {
    replacement.clear();
    if (!options.clamp && !options.watch)
        return true;
    auto fail = [&](const char *reason) {
        why = reason;
        return false;
    };
    if (code.size() < 5 || code[0] != 0x07230203 || !code[3] || code[3] > 0x3fffff)
        return fail("descriptor guard: invalid module");
    std::vector<Id> ids(code[3]);
    uint32_t u32 = 0, i32 = 0, boolean = 0, void_id = 0, push = 0, storage_ptr = 0, push_ptr = 0;
    size_t types = 0, functions = 0, entry = 0;
    bool vulkan = false, collision = false;
    struct Site {
        size_t at;
        uint32_t part;
    };
    std::vector<Site> sites;
    bool watch = false;
    uint64_t fingerprint = 0xcbf29ce484222325ull;
    // Walk the final module, not a bytecode hash or a presumed descriptor layout. Set 2 tables
    // and set 3 bindings 4/5 are individual buffers, not descriptor arrays.
    for (size_t at = 5; at < code.size();) {
        const auto *w = code.data() + at;
        const uint32_t n = w[0] >> 16;
        const auto op = uint16_t(w[0]);
        if (!n || n > code.size() - at)
            return fail("descriptor guard: truncated instruction");
        if (!types && op >= OpTypeVoid && op <= OpTypeFunction)
            types = at;
        if (op == OpFunction && !functions)
            functions = at;
        if (op == OpEntryPoint) {
            if (entry || n < 4 || n == 65535)
                return fail("descriptor guard: expected one entry");
            entry = at;
        }
        if (op == OpMemoryModel && n == 3)
            vulkan = w[2] == 3;
        if (op == OpDecorate && n >= 3 && w[1] < ids.size()) {
            auto &id = ids[w[1]];
            if (w[2] == DecDescriptorSet && n == 4) {
                id.set = w[3];
                collision |= w[3] == Guard::kSet;
            }
            if (w[2] == DecBinding && n == 4)
                id.binding = w[3];
            if (w[2] == DecNonUniform)
                id.nonuniform = true;
        }
        if (n >= 2 && w[1] < ids.size()) {
            if (op == OpTypeInt && n == 4 && w[2] == 32)
                (w[3] ? i32 : u32) = w[1];
            if (op == OpTypeBool)
                boolean = w[1];
            if (op == OpTypeVoid)
                void_id = w[1];
            if (op == OpTypeArray || op == OpTypeRuntimeArray)
                ids[w[1]].array = true;
            if (op == OpTypePointer && n == 4 && w[3] < ids.size()) {
                ids[w[1]].target = w[3];
                if (u32 && w[3] == u32 && w[2] == StorageBuffer)
                    storage_ptr = w[1];
                if (u32 && w[3] == u32 && w[2] == PushConstant)
                    push_ptr = w[1];
            }
            if (op == OpVariable && n >= 4 && w[2] < ids.size()) {
                ids[w[2]].target = ids[w[1]].target;
                if (w[3] == PushConstant)
                    push = w[2];
            }
            if (n >= 3 && w[2] < ids.size() && w[1] && (w[1] == u32 || w[1] == i32))
                ids[w[2]].type = w[1];
        }
        if ((op == OpAccessChain || op == kInBoundsAccessChain) && n >= 5 && w[3] < ids.size()) {
            const auto &base = ids[w[3]];
            const int part = partition(base);
            if (options.clamp && part >= 0 && ids[base.target].array) {
                if (!options.capacities[part])
                    return fail("descriptor guard: missing partition");
                sites.push_back({at, uint32_t(part)});
            } else if (options.watch && base.set == 3 && base.binding == 4) {
                if (n != 6 || ids[base.target].array)
                    return fail("heap watch: unexpected heap words layout");
                watch = true;
                sites.push_back({at, Guard::HeapRange});
            }
        }
        at += n;
    }
    if (sites.empty())
        return true;
    if (!types || !entry || !functions || !u32 || !void_id || collision)
        return fail("descriptor guard: unsupported interface");
    // Same byte-wise FNV-1a as the pipeline's code_hash. A program hash and a module hash are different.
    const auto *bytes = reinterpret_cast<const uint8_t *>(code.data());
    for (size_t i = 0; i < code.size() * sizeof(uint32_t); ++i)
        fingerprint = (fingerprint ^ bytes[i]) * 0x100000001b3ull;
    uint32_t next = code[3];
    auto id = [&]() { return next++; };
    Words annotations, globals, helper, body;
    std::unordered_map<uint32_t, uint32_t> constants;
    auto c = [&](uint32_t x) {
        auto &v = constants[x];
        if (!v) {
            v = id();
            Module::put(globals, OpConstant, {u32, v, x});
        }
        return v;
    };
    if (!boolean) {
        boolean = id();
        Module::put(globals, OpTypeBool, {boolean});
    }
    if (!storage_ptr) {
        storage_ptr = id();
        Module::put(globals, OpTypePointer, {storage_ptr, StorageBuffer, u32});
    }
    const uint32_t array = id(), block = id(), ptr = id(), stats = id();
    Module::put(annotations, OpDecorate, {array, DecArrayStride, 4});
    Module::put(annotations, OpMemberDecorate, {block, 0, DecOffset, 0});
    Module::put(annotations, OpDecorate, {block, DecBlock});
    Module::put(annotations, OpDecorate, {stats, DecDescriptorSet, Guard::kSet});
    Module::put(annotations, OpDecorate, {stats, DecBinding, 0});
    Module::put(globals, OpTypeRuntimeArray, {array, u32});
    Module::put(globals, OpTypeStruct, {block, array});
    Module::put(globals, OpTypePointer, {ptr, StorageBuffer, block});
    Module::put(globals, OpVariable, {ptr, stats, StorageBuffer});

    // Keep the caller's control flow and phi predecessors intact. Only the invalid branch
    // touches the counters. Latch the first sample, then publish its ready word last.
    const auto sig = id(), report = id(), valid = id(), offset = id(), value = id(), limit = id();
    Module::put(globals, OpTypeFunction, {sig, void_id, boolean, u32, u32, u32});
    Module::put(helper, OpFunction, {void_id, report, 0, sig});
    Module::put(helper, OpFunctionParameter, {boolean, valid});
    for (auto v : {offset, value, limit})
        Module::put(helper, OpFunctionParameter, {u32, v});
    const auto bad = id(), done = id(), sample = id(), merge = id();
    Module::put(helper, OpLabel, {id()});
    Module::put(helper, OpSelectionMerge, {done, 0});
    Module::put(helper, OpBranchConditional, {valid, done, bad});
    Module::put(helper, OpLabel, {bad});
    auto word_ptr = [&](uint32_t k) {
        const auto index = id(), addr = id();
        Module::put(helper, OpIAdd, {u32, index, offset, c(k)});
        Module::put(helper, OpAccessChain, {storage_ptr, addr, stats, c(0), index});
        return addr;
    };
    const auto prior = id(), first = id();
    Module::put(helper, OpAtomicIAdd, {u32, prior, word_ptr(0), c(vulkan ? 5 : 1), c(0), c(1)});
    Module::put(helper, OpIEqual, {boolean, first, prior, c(0)});
    Module::put(helper, OpSelectionMerge, {merge, 0});
    Module::put(helper, OpBranchConditional, {first, sample, merge});
    Module::put(helper, OpLabel, {sample});
    Module::put(helper, OpStore, {word_ptr(1), value});
    Module::put(helper, OpStore, {word_ptr(2), limit});
    Module::put(helper, OpStore, {word_ptr(4), c(uint32_t(fingerprint))});
    Module::put(helper, OpStore, {word_ptr(5), c(uint32_t(fingerprint >> 32))});
    Module::put(helper, OpAtomicExchange, {u32, id(), word_ptr(3), c(vulkan ? 5 : 1), c(0x44), c(1)});
    Module::put(helper, OpBranch, {merge});
    Module::put(helper, OpLabel, {merge});
    Module::put(helper, OpBranch, {done});
    Module::put(helper, OpLabel, {done});
    Module::put(helper, OpReturn, {});
    Module::put(helper, OpFunctionEnd, {});

    // Read the expected length from an independent push word, never from the descriptor under test.
    uint32_t member = 0;
    size_t push_at = 0;
    if (watch && push) {
        for (size_t at = 5; at < types; at += code[at] >> 16) {
            if (uint16_t(code[at]) == OpMemberDecorate && code[at] >> 16 == 5 && code[at + 1] == ids[push].target &&
                code[at + 3] == DecOffset && code[at + 4] >= Guard::kExpectedWordsOffset)
                return fail("heap watch: push layout already occupies the diagnostic word");
        }
        for (size_t at = types; at < functions; at += code[at] >> 16) {
            if (uint16_t(code[at]) == OpTypeStruct && code[at + 1] == ids[push].target) {
                push_at = at;
                member = (code[at] >> 16) - 2;
                break;
            }
        }
        if (!push_at)
            return fail("heap watch: missing push layout");
        Module::put(annotations, OpMemberDecorate, {ids[push].target, member, DecOffset, Guard::kExpectedWordsOffset});
        if (!push_ptr) {
            push_ptr = id();
            Module::put(globals, OpTypePointer, {push_ptr, PushConstant, u32});
        }
    }
    auto check = [&](uint32_t part, uint32_t val, uint32_t cap, uint16_t op) {
        const auto ok = id();
        Module::put(body, op, {boolean, ok, val, cap});
        Module::put(body, OpFunctionCall, {void_id, id(), report, ok, c(part * Guard::kWordsPerCounter), val, cap});
        return ok;
    };
    size_t cursor = functions;
    for (auto [at, part] : sites) {
        if (at < cursor)
            return fail("descriptor guard: invalid access location");
        body.insert(body.end(), code.begin() + cursor, code.begin() + at);
        const bool heap = part == Guard::HeapRange;
        const size_t operand = at + (heap ? 5 : 4);
        const uint32_t original = code[operand];
        if (original >= ids.size() || !ids[original].type)
            return fail("descriptor guard: expected 32-bit index");
        uint32_t index = original;
        if (ids[original].type == i32) {
            index = id();
            Module::put(body, OpBitcast, {u32, index, original});
        }
        if (heap) {
            const auto length = id();
            Module::put(body, kArrayLength, {u32, length, code[at + 3], 0});
            if (push) {
                const auto p = id(), expected = id();
                Module::put(body, OpAccessChain, {push_ptr, p, push, c(member)});
                Module::put(body, OpLoad, {u32, expected, p});
                check(Guard::HeapLength, length, expected, OpIEqual);
            }
            check(part, index, length, OpULessThan);
            cursor = at; // observe word loads, never substitute another word
        } else {
            const auto ok = check(part, index, c(options.capacities[part]), OpULessThan);
            const auto safe = id();
            Module::put(body, OpSelect, {u32, safe, ok, index, c(0)});
            if (ids[original].nonuniform)
                Module::put(annotations, OpDecorate, {safe, DecNonUniform});
            body.insert(body.end(), code.begin() + at, code.begin() + operand);
            body.push_back(safe);
            cursor = operand + 1;
        }
    }
    if (next > 0x3fffff)
        return fail("descriptor guard: too many ids");
    auto append = [&](const Words &w) { replacement.insert(replacement.end(), w.begin(), w.end()); };
    replacement.assign(code.begin(), code.begin() + 5);
    replacement[3] = next;
    for (size_t at = 5; at < functions; at += code[at] >> 16) {
        if (at == types)
            append(annotations);
        const uint32_t n = code[at] >> 16;
        const bool extend = at == push_at || (at == entry && code[1] >= 0x00010400);
        replacement.push_back(code[at] + (extend ? 1u << 16 : 0u));
        replacement.insert(replacement.end(), code.begin() + at + 1, code.begin() + at + n);
        if (extend)
            replacement.push_back(at == entry ? stats : u32);
    }
    append(globals);
    append(body);
    replacement.insert(replacement.end(), code.begin() + cursor, code.end());
    append(helper);
    return true;
}
} // namespace host::gfx
