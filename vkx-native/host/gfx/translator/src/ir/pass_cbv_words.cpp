// Guarded constant-buffer word specialization (Input::cbv_words, xlat::CbvWordFact).
//
// Candidates: the words of uniform (non-glc) constant-offset scalar buffer loads in the entry block whose V# is one
// direct-root table descriptor (its four words read from one uniform block at consecutive offsets of the table's root
// argument). Every candidate that decides some conditional branch (its condition a pure scalar function of candidate
// words and constants, so it folds away given them) is published as a CbvWordSlot: the recipe a profile observes.
//
// Specialization: given facts for some of those words, the entry block is split after the last of their loads, and a
// guard (every word equal to its fact's value) branches to a copy of the rest of the program in which the words are
// the facts' constants, or else to the program itself. The guard is uniform (scalar loads of one descriptor), and both
// sides read exactly the memory the program reads, so the translation is exact for every buffer contents, including a
// buffer the GPU wrote: a wrong fact only costs the guard. Candidate loads are at least workgroup-uniform, so every
// wave of a workgroup takes the same side (barriers stay matched).
//
// Measured (RTX 5080 frame-bench, 1080p, paired, 19489 / 19484 with their material-flags word): a matching guard
// -0.7..-16% / -4.9..-22% depending on the word's value (+1.5% for 19489 at 0), a failing guard +7.4% / +0.7%;
// the module is ~1.9x the generic one's code, cold driver compile ~2x, local scratch 32 -> 176..224 B. Opt-in only. The
// folding passes that follow prune the copy's dead branches. The copy's blocks keep their original's decoded range
// (Cfg::Block first/last/orig) for the analyses that read the console instructions of a block (loop guards, fault
// records).
#include "pass.h"
#include "spv_mem_impl.h"

#include <algorithm>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace xlat::ir {

namespace {

constexpr uint32_t kMaxWords = 64; // candidates tracked per program (branch dependence is a 64-bit mask)

struct Word {
    ValueId load = 0;
    ValueId extract = 0;
    uint8_t root_table = 0;
    uint16_t desc_byte_offset = 0;
    uint32_t word_byte_offset = 0;
    uint16_t branches = 0;
};

bool same_slot(const Word& w, const CbvWordFact& f) {
    return w.root_table == f.root_table && w.desc_byte_offset == f.desc_byte_offset &&
           w.word_byte_offset == f.word_byte_offset;
}

// The direct-root table descriptor an SBufferLoad's V# words come from.
bool direct_root_vsharp(const IrModule& m, const IrInst& ld, uint8_t& table, uint16_t& desc) {
    mem::RootWord rw[4];
    for (int k = 0; k < 4; k++)
        rw[k] = mem::extract_root_word(m, ld.args[k]);
    if (rw[0].kind != mem::RootWord::Ubo || !rw[0].root_arg || rw[0].blk > 2 || rw[0].val > 0xfff0u)
        return false;
    for (uint32_t k = 1; k < 4; k++)
        if (rw[k].kind != mem::RootWord::Ubo || rw[k].blk != rw[0].blk || rw[k].root_arg != rw[0].root_arg ||
            rw[k].val != rw[0].val + 4u * k)
            return false;
    table = uint8_t(rw[0].blk);
    desc = uint16_t(rw[0].val);
    return true;
}

// Pure scalar ALU: a value computed by one of these from decided operands is decided.
bool decided_op(Op op) {
    switch (op) {
    case Op::Copy:
    case Op::Bitcast:
    case Op::Select:
    case Op::LNot:
    case Op::LAnd:
    case Op::LOr:
    case Op::LXor:
    case Op::ICmp:
    case Op::FCmp:
    case Op::IAdd:
    case Op::ISub:
    case Op::IMul:
    case Op::IAnd:
    case Op::IOr:
    case Op::IXor:
    case Op::IXnor:
    case Op::INot:
    case Op::IAndN2:
    case Op::IOrN2:
    case Op::IShl:
    case Op::ILShr:
    case Op::IAShr:
    case Op::IBfeU:
    case Op::IBfeS:
    case Op::IBfi:
    case Op::IBfm:
    case Op::IBcnt:
        return true;
    default:
        return false;
    }
}

bool live(const IrModule& m, ValueId id) {
    return id && id < m.insts.size() && !(m.insts[id].flags & IF_Dead);
}

// The entry block's candidate words, each with the conditional branches whose condition it decides.
std::vector<Word> candidate_words(const IrModule& m) {
    std::vector<Word> words;
    if (m.rpo.empty() || m.rpo[0] != 0)
        return words;
    const IrBlock& b0 = m.blocks[0];
    std::unordered_map<ValueId, std::vector<size_t>> by_load;
    for (ValueId id : b0.body) {
        const IrInst& ld = m.insts[id];
        uint32_t off = 0;
        uint8_t table = 0;
        uint16_t desc = 0;
        if (!live(m, id) || ld.op != Op::SBufferLoad || (ld.flags & (IF_Glc | IF_Dlc)) || ld.scope < Scope::Workgroup ||
            ld.extra.empty() || !m.is_const32(ld.extra[0], off) || !direct_root_vsharp(m, ld, table, desc))
            continue;
        by_load[id];
        for (ValueId x : b0.body) { // the load's words, extracted in the entry block
            const IrInst& e = m.insts[x];
            if (live(m, x) && e.op == Op::Extract && e.args[0] == id && words.size() < kMaxWords)
                words.push_back({id, x, table, desc, off + 4u * e.sub, 0});
        }
    }
    if (words.empty())
        return words;
    // Decided values: functions of candidate words and constants alone (the words' masks), through pure scalar ALU.
    // A branch whose condition is decided is one the facts fold away.
    std::vector<uint64_t> mask(m.insts.size(), 0);
    std::vector<uint8_t> decided(m.insts.size(), 0);
    for (size_t i = 0; i < words.size(); i++) {
        mask[words[i].extract] |= 1ull << i;
        decided[words[i].extract] = 1;
    }
    auto is_decided = [&](ValueId v) {
        if (!v || v >= m.insts.size())
            return false;
        const Op op = m.insts[v].op;
        return decided[v] || op == Op::Const32 || op == Op::Const64 || op == Op::ConstBool;
    };
    for (BlockId b : m.rpo)
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if (!live(m, id) || decided[id] || !decided_op(ins.op) || !ins.extra.empty())
                continue;
            bool all = true;
            uint64_t d = 0;
            for (ValueId a : ins.args)
                if (a) {
                    all &= is_decided(a);
                    d |= mask[a];
                }
            if (all && d) {
                decided[id] = 1;
                mask[id] = d;
            }
        }
    for (BlockId b : m.rpo) {
        const IrBlock& B = m.blocks[b];
        if (!live(m, B.term) || m.insts[B.term].op != Op::CondBranch || !decided[m.insts[B.term].args[0]])
            continue;
        const uint64_t d = mask[m.insts[B.term].args[0]];
        for (size_t i = 0; i < words.size(); i++)
            if ((d >> i & 1) && words[i].branches < 0xffff)
                words[i].branches++;
    }
    std::erase_if(words, [](const Word& w) { return w.branches == 0; });
    return words;
}

BlockId add_block(IrModule& m) {
    const BlockId id = BlockId(m.blocks.size());
    m.blocks.emplace_back();
    m.blocks[id].id = id;
    return id;
}

ValueId add_inst(IrModule& m, BlockId b, Op op, Ty ty, ValueId a0, ValueId a1, uint8_t sub, Scope scope) {
    IrInst ins;
    ins.op = op;
    ins.ty = ty;
    ins.args[0] = a0;
    ins.args[1] = a1;
    ins.sub = sub;
    ins.scope = scope;
    ins.orig_pc = m.insts[a0].orig_pc;
    return m.add(b, std::move(ins));
}

// Splits the entry block after the chosen words' loads and branches on the guard to a copy of the rest of the
// program with the words folded to the facts' values (see the file comment).
void specialize(IrModule& m, Cfg& g, const std::vector<std::pair<Word, uint32_t>>& chosen) {
    IrBlock& b0 = m.blocks[0];
    size_t split = 0;
    for (const auto& [w, value] : chosen)
        for (size_t i = 0; i < b0.body.size(); i++)
            if (b0.body[i] == w.load || b0.body[i] == w.extract)
                split = std::max(split, i + 1);

    // The rest of the entry block becomes block R, which both sides run.
    const BlockId r = add_block(m);
    IrBlock& B0 = m.blocks[0];
    IrBlock& R = m.blocks[r];
    R.body.assign(B0.body.begin() + ptrdiff_t(split), B0.body.end());
    B0.body.resize(split);
    for (ValueId id : R.body)
        m.insts[id].block = r;
    R.term = B0.term;
    m.insts[R.term].block = r;
    R.succs = B0.succs;
    R.preds = {0};
    for (BlockId s : R.succs) {
        for (BlockId& p : m.blocks[s].preds)
            if (p == 0)
                p = r;
        for (ValueId pid : m.blocks[s].phis)
            for (size_t k = 0; k + 1 < m.insts[pid].extra.size(); k += 2)
                if (m.insts[pid].extra[k + 1] == 0)
                    m.insts[pid].extra[k + 1] = r;
    }

    // The guard: every chosen word equal to its value.
    ValueId cond = 0;
    std::unordered_map<ValueId, ValueId> subst;
    for (const auto& [w, value] : chosen) {
        const ValueId k = m.c32(value);
        subst[w.extract] = k;
        const Scope sc = m.insts[w.extract].scope;
        const ValueId eq = add_inst(m, 0, Op::ICmp, Ty::B1, w.extract, k, uint8_t(CmpPred::EQ), sc);
        cond = cond ? add_inst(m, 0, Op::LAnd, Ty::B1, cond, eq, 0, std::min(sc, m.insts[cond].scope)) : eq;
    }

    // Copy every live block but the entry; the copy reads the facts' constants for the chosen words.
    std::vector<BlockId> src;
    for (BlockId b : m.rpo)
        if (b != 0 && !m.blocks[b].dead)
            src.push_back(b);
    src.push_back(r);
    std::unordered_map<BlockId, BlockId> bmap;
    for (BlockId b : src)
        bmap[b] = add_block(m);
    std::unordered_map<ValueId, ValueId> vmap;
    for (BlockId b : src) {
        const BlockId nb = bmap[b];
        const IrBlock ob = m.blocks[b]; // copied: adding instructions grows m.insts, not m.blocks
        auto copy = [&](ValueId id) {
            IrInst ins = m.insts[id];
            ins.block = nb;
            const ValueId nid = ValueId(m.insts.size());
            m.insts.push_back(std::move(ins));
            vmap[id] = nid;
            if (const auto it = m.mem_origins.find(id); it != m.mem_origins.end())
                m.mem_origins[nid] = it->second;
            return nid;
        };
        IrBlock& NB = m.blocks[nb];
        for (ValueId id : ob.phis)
            if (live(m, id))
                NB.phis.push_back(copy(id));
        for (ValueId id : ob.body)
            if (live(m, id))
                m.blocks[nb].body.push_back(copy(id));
        m.blocks[nb].term = ob.term ? copy(ob.term) : 0;
        for (BlockId s : ob.succs)
            m.blocks[nb].succs.push_back(bmap.count(s) ? bmap[s] : s);
        for (BlockId p : ob.preds)
            m.blocks[nb].preds.push_back(bmap.count(p) ? bmap[p] : p);
    }
    auto remap = [&](ValueId v) {
        if (const auto it = subst.find(v); it != subst.end())
            return it->second;
        if (const auto it = vmap.find(v); it != vmap.end())
            return it->second;
        return v;
    };
    for (const auto& [old_id, nid] : vmap) {
        IrInst& ins = m.insts[nid];
        for (ValueId& a : ins.args)
            a = remap(a);
        if (ins.op == Op::Phi) {
            for (size_t k = 0; k + 1 < ins.extra.size(); k += 2) {
                ins.extra[k] = remap(ins.extra[k]);
                if (const auto it = bmap.find(ins.extra[k + 1]); it != bmap.end())
                    ins.extra[k + 1] = it->second;
            }
        } else {
            for (ValueId& a : ins.extra)
                a = remap(a);
        }
        if (ins.op == Op::Branch) {
            ins.imm = bmap.at(BlockId(ins.imm));
        } else if (ins.op == Op::CondBranch) {
            const BlockId t = bmap.at(BlockId(ins.imm)), f = bmap.at(BlockId(ins.imm >> 32));
            ins.imm = uint64_t(t) | (uint64_t(f) << 32);
        }
    }

    // The entry block branches on the guard: taken to the copy, else to the program.
    IrInst br;
    br.op = Op::CondBranch;
    br.ty = Ty::Void;
    br.args[0] = cond;
    br.imm = uint64_t(bmap[r]) | (uint64_t(r) << 32);
    br.scope = m.insts[cond].scope;
    br.orig_pc = m.insts[cond].orig_pc;
    m.blocks[0].term = 0;
    m.add(0, std::move(br));
    m.blocks[0].succs = {bmap[r], r};
    m.blocks[bmap[r]].preds = {0};

    if (g.blocks.size() < m.blocks.size())
        g.blocks.resize(m.blocks.size());
    g.blocks[r].first = g.blocks[0].first;
    g.blocks[r].last = g.blocks[0].last;
    g.blocks[r].orig = g.blocks[0].orig;
    for (const auto& [b, nb] : bmap) {
        g.blocks[nb].first = g.blocks[b].first;
        g.blocks[nb].last = g.blocks[b].last;
        g.blocks[nb].orig = g.blocks[b].orig;
    }
    refresh_ir_cfg(m, g);
}

} // namespace

bool pass_cbv_words(IrModule& m, Cfg& g, const PassOptions& opts, PassStats* st) {
    if (m.compute_shell || m.cbv_words_done)
        return false;
    m.cbv_words_done = true;
    std::vector<Word> words = candidate_words(m);
    // The guard tests the words deciding the most branches first (ties: slot order, so the choice is deterministic).
    std::stable_sort(words.begin(), words.end(), [](const Word& a, const Word& b) { return a.branches > b.branches; });
    std::vector<std::pair<Word, uint32_t>> chosen;
    for (const Word& w : words) {
        if (st)
            st->cbv_word_slots.push_back({w.root_table, w.desc_byte_offset, w.word_byte_offset, w.branches, false});
        if (chosen.size() >= kMaxCbvWordFacts)
            continue;
        for (const CbvWordFact& f : opts.cbv_words)
            if (same_slot(w, f)) {
                chosen.push_back({w, f.value});
                if (st)
                    st->cbv_word_slots.back().applied = true;
                break;
            }
    }
    if (st) { // one slot per word, however many loads read it
        auto key = [](const CbvWordSlot& s) { return std::tie(s.root_table, s.desc_byte_offset, s.word_byte_offset); };
        std::vector<CbvWordSlot>& v = st->cbv_word_slots;
        std::sort(v.begin(), v.end(), [&](const auto& a, const auto& b) { return key(a) < key(b); });
        size_t n = 0;
        for (const CbvWordSlot& s : v) {
            if (n && key(v[n - 1]) == key(s)) {
                v[n - 1].branches = uint16_t(std::min(0xffff, v[n - 1].branches + s.branches));
                v[n - 1].applied |= s.applied;
            } else {
                v[n++] = s;
            }
        }
        v.resize(n);
    }
    if (chosen.empty() || !m.blocks[0].preds.empty() || !m.blocks[0].phis.empty() || !live(m, m.blocks[0].term))
        return false;
    specialize(m, g, chosen);
    if (st)
        st->cbv_words_specialized = uint32_t(chosen.size());
    return true;
}

} // namespace xlat::ir
