// Basic blocks, dominators, loops, and the dominator-tree structuring (Ramsey, "Beyond Relooper", 2022) as a flat
// list of events the emitter walks: no dispatch variable, every block emitted once. Code is duplicated only to make an
// irreducible graph reducible (node splitting, cfg.cpp): a copied block is a block of its own over the same
// instructions.
//
// The graph follows the census's successor rule (tests/census.py, cfg and blocks_of) exactly, and the
// structuring is its cfg_stats written without recursion, so that the counts can be compared program by program.
#pragma once

#include "program.h"

#include <cstdint>
#include <vector>

namespace xlat {

struct Cfg {
    struct Block {
        uint32_t first, last;    // instruction indices (inclusive)
        uint32_t succ_at, nsucc; // successors in Cfg::succ, in the census's order (branch target first)
        uint32_t pred_at, npred; // predecessors in Cfg::pred
        uint32_t rpo;            // reverse post-order number
        uint32_t idom;           // immediate dominator (the entry's is itself)
        bool header, merge;      // loop header; two or more forward predecessors
        uint32_t orig;           // the block this one is a copy of (itself when it is not a copy)
    };
    std::vector<Block> blocks;        // in offset order, then the copies node splitting made; block 0 is the entry
    std::vector<uint32_t> succ, pred; // edge lists
    std::vector<uint32_t> order;      // blocks in reverse post-order
    std::vector<uint64_t> back;       // back edges as (from << 32 | to), sorted
    uint32_t irreducible_edges = 0;   // retreating edges whose target does not dominate their source
    uint32_t loops = 0;
    uint32_t split_instructions = 0; // instructions in the copies (at most the program's own count)
    // working storage
    std::vector<uint32_t> leader, tmp, tmp2;

    bool is_back(uint32_t from, uint32_t to) const;
    bool dominates(uint32_t a, uint32_t b) const;
    // How many loops each of the first `nblocks` blocks is in (a loop: its header and every block that reaches one
    // of the header's back edges without passing the header).
    std::vector<uint32_t> loop_depths(size_t nblocks) const;
};

// Builds the graph over a decoded program's reachable instructions. With `split`, an irreducible graph is made
// reducible by node splitting where the copies stay within the bound; without it the graph is the census's.
void build_cfg(const Decoded& d, Cfg& g, bool split = true);

// The structured form, as events in emission order.
struct Event {
    enum Kind : uint8_t {
        open_loop,   // a: header block
        close_loop,  // a: header block
        open_block,  // a: the merge block this construct ends at (a forward branch to it leaves the construct)
        close_block, // a: the merge block
        node,        // a: a basic block's instructions
        branch_if,   // a: the block ending in a two-way branch; the next events up to branch_else are the taken side
        branch_else, // a: the block; the events up to branch_end are the fall-through side
        branch_end,  // a: the block
        go_continue, // a: from, b: loop header, c: loops crossed (0: the innermost loop)
        go_break,    // a: from, b: merge block, c: blocks crossed << 16 | loops crossed (0, 0: a plain exit)
        go_return,   // a: from (no successor: program end, or s_setpc with no return site)
    } kind;
    uint32_t a = 0, b = 0, c = 0;
};

struct Structure {
    std::vector<Event> events;
    // The census's counts (cfg_stats).
    uint32_t direct = 0, breaks = 0, ladder = 0, ladder_loop = 0, cont_outer = 0, maxdepth = 0, blocks_wrapped = 0;
    // working storage
    struct Frame {
        uint8_t kind; // 0 if, 1 block, 2 loop
        uint32_t node;
        int32_t parent;
    };
    std::vector<Frame> frames;
    struct Task {
        uint8_t kind;
        uint32_t x, i;
        int32_t ctx;
    };
    std::vector<Task> tasks;
    std::vector<uint32_t> children_at, children;
};

// Structures a reducible graph. Returns false when the graph is irreducible (the caller refuses it): node splitting
// was not asked for, or would have copied more than the bound.
bool structure(const Cfg& g, Structure& s);

} // namespace xlat
