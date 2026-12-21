// Unit P1, private: descriptor and address origins (src/ir/pass_origins.cpp), run by pass_fold.
#pragma once

#include "pass.h"

#include <string>

namespace xlat::ir {

// Sets IrModule::mem_origins, IF_RangeDirect, IF_StorageSlot, IF_NonCodeAddr (when opts.non_code_global_load),
// atomic64_slots and block_bytes from the folded form, and rewrites the builder's `s_and_b32 sN, <table high>, 0xff`
// to a copy of its operand (the identity under the contract). Returns the number of memory sites given an origin;
// appends a census to *stats when given.
uint32_t find_origins(IrModule& m, const PassOptions& opts, std::string* stats);

// Conservative standalone non-code address proof for GlobalLoad/SLoad when pass_origins did not run (e.g. raw
// translate_code / compute_shell unit tests). Returns true only when every active lane's address is provably unable
// to target [kPcBase, kPcBase + code_span).
bool prove_non_code_addr_standalone(const IrModule& m, const IrInst& ins);

} // namespace xlat::ir
