// Private shared helpers between pass_exec_rbw.cpp and pass_exec_mask_cse.cpp.
#pragma once

#include "pass_exec_rbw_internal.h"

#include <vector>

namespace xlat::ir::exec_rbw_detail {

// Instruction ordering map matching `verify_ir` (0 for entry_values, 1.. for phis/body).
inline std::vector<uint32_t> build_exec_inst_pos(const IrModule& m) {
    std::vector<uint32_t> inst_pos(m.insts.size(), ~0u);
    for (ValueId id : m.entry_values)
        if (id < inst_pos.size())
            inst_pos[id] = 0;
    for (BlockId b : m.rpo) {
        const IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        uint32_t ord = 1;
        for (ValueId pid : B.phis)
            if (!(m.insts[pid].flags & IF_Dead) && pid < inst_pos.size())
                inst_pos[pid] = ord++;
        for (ValueId id : B.body)
            if (!(m.insts[id].flags & IF_Dead) && id < inst_pos.size())
                inst_pos[id] = ord++;
    }
    return inst_pos;
}

// Collapse newly trivial Phis (all non-self arms identical and dominating).
inline bool collapse_trivial_phis(IrModule& m, const Cfg& g, const std::vector<uint32_t>& inst_pos) {
    std::vector<ValueId> prep;
    bool any_phi = false;
    for (BlockId b : m.rpo) {
        if (m.blocks[b].dead)
            continue;
        for (ValueId pid : m.blocks[b].phis) {
            IrInst& pi = m.insts[pid];
            if (pi.flags & IF_Dead)
                continue;
            ValueId uniq = 0;
            bool multi = false;
            for (size_t k = 0; k + 1 < pi.extra.size(); k += 2) {
                const ValueId v = pi.extra[k];
                if (v == pid)
                    continue;
                if (!uniq)
                    uniq = v;
                else if (uniq != v) {
                    multi = true;
                    break;
                }
            }
            if (!multi && uniq && uniq < m.insts.size() && !(m.insts[uniq].flags & IF_Dead) &&
                val_dom_block(m, g, inst_pos, uniq, b)) {
                if (prep.empty())
                    prep.assign(m.insts.size(), 0);
                prep[pid] = uniq;
                pi.flags |= IF_Dead;
                any_phi = true;
            }
        }
    }
    if (any_phi)
        apply_replacements(m, prep);
    return any_phi;
}

} // namespace xlat::ir::exec_rbw_detail
