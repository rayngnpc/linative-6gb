#include "spv_image_bounds.h"
#include "spv_opt_internal.h"

#include <algorithm>
#include <span>
#include <vector>

namespace xlat::ir {
namespace {
struct Block {
    size_t label = 0, merge = 0, end = 0;
    unsigned preds = 0;
    bool fetch = false;
};

struct Edit {
    size_t start, end;
    std::vector<uint32_t> words;
};

bool coordinate_test(std::span<const uint32_t> body) {
    bool converts = false, compares = false;
    // Bound the extra work for invocations rejected by the first test.
    unsigned instructions = 0;
    while (!body.empty()) {
        if (++instructions > 8)
            return false;
        const uint16_t op = uint16_t(body[0]);
        if (op == spv_opt::OpConvertSToF || op == spv::OpConvertUToF)
            converts = true;
        else if (op >= spv_opt::OpFOrdEqual && op <= spv_opt::OpFUnordGreaterThanEqual)
            compares = true;
        else if (op < spv::OpLogicalEqual || op > spv::OpLogicalNot)
            return false;
        body = body.subspan(body[0] >> 16);
    }
    return converts && compares;
}
} // namespace

void fuse_image_bounds_guards(spv::Module& m) {
    // Only the emitter's validated Independent compute form reaches here. Work after GVN so the
    // per-lane EXEC proofs have already discharged the votes and the skip-edge values are SSA.
    const auto code = std::span<const uint32_t>(m.code);
    std::vector<Block> blocks(m.bound);
    std::vector<uint32_t> selections;
    uint32_t current = 0;
    for (size_t i = 0; i < code.size();) {
        const auto w = code.subspan(i, code[i] >> 16);
        switch (uint16_t(w[0])) {
        case spv::OpLabel:
            current = w[1];
            blocks[current].label = i;
            break;
        case spv::OpSelectionMerge:
            if (w[2] == 0) {
                blocks[current].merge = i;
                selections.push_back(current);
            }
            break;
        case spv::OpBranch:
            ++blocks[w[1]].preds;
            blocks[current].end = i;
            break;
        case spv::OpBranchConditional:
            ++blocks[w[2]].preds;
            ++blocks[w[3]].preds;
            blocks[current].end = i;
            break;
        case spv::OpSwitch:
            // A case literal can coincide with a label. Counting it as an extra predecessor
            // conservatively excludes that block, for both 32-bit and 64-bit selectors.
            for (auto target : w.subspan(2))
                if (target < blocks.size())
                    ++blocks[target].preds;
            break;
        case spv::OpImageFetch:
            blocks[current].fetch = true;
            break;
        }
        i += w.size();
    }

    std::vector<Edit> edits;
    for (uint32_t first : selections) {
        const auto& a = blocks[first];
        if (a.end != a.merge + 3 || code[a.end] != ((4u << 16) | spv::OpBranchConditional))
            continue;
        const uint32_t exit = code[a.end + 2], next = code[a.end + 3];
        const auto& b = blocks[next];
        if (first == next || exit == next || code[a.merge + 1] != next || b.preds != 1 || !b.merge ||
            b.end != b.merge + 3 || code[b.end] != ((4u << 16) | spv::OpBranchConditional) || code[b.end + 2] != exit)
            continue;
        const uint32_t body = code[b.end + 3];
        const auto& load = blocks[body];
        if (code[b.merge + 1] != body || load.preds != 1 || !load.fetch || uint16_t(code[load.end]) != spv::OpBranch ||
            code[load.end + 1] != exit || blocks[exit].preds != 3 ||
            !coordinate_test(code.subspan(b.label + 2, b.merge - b.label - 2)))
            continue;

        // The same three predecessors reach every Phi. Both rejected coordinates must carry
        // exactly the same value, including accumulators on loop exits.
        const size_t mark = edits.size();
        bool equal = true;
        for (size_t i = blocks[exit].label + 2; i < code.size(); i += code[i] >> 16) {
            const auto w = code.subspan(i, code[i] >> 16);
            const uint16_t op = uint16_t(w[0]);
            if (op == 8 /* OpLine */ || op == 317 /* OpNoLine */)
                continue;
            if (op != spv::OpPhi)
                break;
            size_t from_first = 0, from_next = 0;
            for (size_t k = 3; k < w.size(); k += 2) {
                if (w[k + 1] == first)
                    from_first = k;
                if (w[k + 1] == next)
                    from_next = k;
            }
            if (!from_first || !from_next || w[from_first] != w[from_next]) {
                equal = false;
                break;
            }
            auto& phi = edits.emplace_back(Edit{i, i + w.size(), {w.begin(), w.end()}}).words;
            phi.erase(phi.begin() + from_first, phi.begin() + from_first + 2);
            phi[0] -= 2u << 16;
        }
        if (!equal) {
            edits.resize(mark);
            continue;
        }

        // Keep the labels for enclosing structured control. The select masks the second
        // predicate on lanes that originally skipped it, even if its value is undefined.
        const uint32_t combined = m.id(), skip = code[a.end + 1];
        edits.push_back({a.merge, a.end + 4, {(2u << 16) | spv::OpBranch, next}});
        edits.push_back(
            {b.merge, b.merge, {(6u << 16) | spv::OpSelect, m.t_bool(), combined, skip, skip, code[b.end + 1]}});
        edits.push_back({b.end + 1, b.end + 2, {combined}});
    }

    if (edits.empty())
        return;
    std::ranges::sort(edits, {}, &Edit::start);
    std::vector<uint32_t> out;
    out.reserve(code.size());
    size_t pos = 0;
    for (const auto& edit : edits) {
        out.insert(out.end(), code.begin() + pos, code.begin() + edit.start);
        out.insert(out.end(), edit.words.begin(), edit.words.end());
        pos = edit.end;
    }
    out.insert(out.end(), code.begin() + pos, code.end());
    m.code = std::move(out);
}
} // namespace xlat::ir
