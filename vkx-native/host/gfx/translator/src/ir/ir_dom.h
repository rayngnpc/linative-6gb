// The IR's dominators (Cooper, Harvey and Kennedy over IrModule::rpo) as a flat table, {rpo index, immediate
// dominator} per block: the memory writer keeps one a module in its cache (spv_mem_range.cpp, ir_dominates) and
// lower_buf.cpp places range lookups by one. A block the order does not hold has neither (kNone).
#pragma once

#include "ir.h"

#include <vector>

namespace xlat::ir {

struct IrDom {
    static constexpr uint32_t kNone = ~0u;
    std::vector<uint32_t> d;

    uint32_t rpo(BlockId b) const { return 2 * size_t(b) < d.size() ? d[2 * b] : kNone; }
    BlockId idom(BlockId b) const { return 2 * size_t(b) < d.size() ? BlockId(d[2 * b + 1]) : BlockId(kNone); }

    static void build(const Cfg& cfg, std::vector<uint32_t>& d) {
        d.assign(2 * cfg.blocks.size(), kNone);
        for (BlockId b : cfg.order) {
            d[2 * b] = cfg.blocks[b].rpo;
            d[2 * b + 1] = cfg.blocks[b].idom;
        }
    }

    static void build(const IrModule& ir, std::vector<uint32_t>& d) {
        const size_t nb = ir.blocks.size();
        d.assign(2 * nb, kNone);
        for (size_t k = 0; k < ir.rpo.size(); k++)
            if (ir.rpo[k] < nb)
                d[2 * ir.rpo[k]] = uint32_t(k);
        if (ir.rpo.empty())
            return;
        const BlockId entry = ir.rpo[0];
        d[2 * entry + 1] = entry;
        for (bool changed = true; changed;) {
            changed = false;
            for (size_t k = 1; k < ir.rpo.size(); k++) {
                const BlockId bb = ir.rpo[k];
                uint32_t nd = kNone;
                for (BlockId p : ir.blocks[bb].preds) {
                    if (p >= nb || d[2 * p + 1] == kNone)
                        continue;
                    if (nd == kNone) {
                        nd = p;
                        continue;
                    }
                    uint32_t x = p, y = nd;
                    while (x != y) {
                        while (d[2 * x] > d[2 * y])
                            x = d[2 * x + 1];
                        while (d[2 * y] > d[2 * x])
                            y = d[2 * y + 1];
                    }
                    nd = x;
                }
                if (nd != kNone && d[2 * bb + 1] != nd) {
                    d[2 * bb + 1] = nd;
                    changed = true;
                }
            }
        }
    }

    // Whether block a dominates block b (a block outside the order dominates only itself).
    static bool dominates(const std::vector<uint32_t>& d, BlockId a, BlockId b) {
        const size_t nb = d.size() / 2;
        if (a >= nb || b >= nb || d[2 * a] == kNone || d[2 * b] == kNone)
            return a == b;
        for (uint32_t x = b;; x = d[2 * x + 1]) {
            if (x == a)
                return true;
            if (x == d[2 * x + 1] || d[2 * x + 1] == kNone)
                return false;
        }
    }
    bool dominates(BlockId a, BlockId b) const { return dominates(d, a, b); }
};

} // namespace xlat::ir
