// Which descriptor-table slot a memory instruction's descriptor is read from, and its kind (e-int; callable by any
// analysis). A table's slots are its SRVs, then its UAVs, then its CBVs, then its samplers, 32 bytes each
// (areas/graphics/q38-root-signature.md, "A table slot's kind"; RootSig::tables). The facts come from the origins pass
// (IrModule::mem_origins), so every answer here is "unknown" unless Pass_Origins ran.
#pragma once

#include "ir.h"

namespace xlat::ir {

using xlat::SlotKind;

struct DescriptorSlot {
    int32_t table = -1; // its ordinal in RootSig::tables, -1 when not shown
    uint32_t index = 0; // the slot in that table
    SlotKind kind = SlotKind::unknown;
};

// The slot a descriptor word (an Extract of a scalar load from a table argument at a constant offset, or a Phi of such
// words all from one slot) was read from.
DescriptorSlot descriptor_slot(const IrModule& ir, ValueId word);

// A buffer descriptor made from a root view (a root SRV or UAV): word 0 the view's low dword, word 1 its high dword
// with only bits 16 and up set over it (the stride; the base's bits 47:32 are the view's), words 2 and 3 anything
// (they size and format the view, not which resource it is). Its index in RootSig::views, or -1.
int32_t root_view_of(const IrModule& ir, const ValueId words[4]);

// A buffer or image load whose descriptor words all come from one SRV or CBV slot, or a buffer load through a root SRV:
// no store of the same draw reaches what it reads. The platform rule: D3D12's unordered-access state excludes every
// read state, so a resource bound through an SRV or a CBV in a draw is bound through no UAV in it (the game was built
// against D3D12's resource states). False when the descriptor is not shown to come from one slot or a root SRV, the
// slot or view is writable (a UAV), or (for a slot) the origins pass has not run.
bool load_reads_readonly_slot(const IrModule& ir, ValueId load);

} // namespace xlat::ir
