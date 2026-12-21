// The mesh stage's wave mode (owner: e-mesh), carried over from src/emit/stage_mesh.cpp (mesh_lanes, the dropped
// barriers) and module.cpp's convergent retry.
//
// A console mesh group is 128 threads in two 64-lane waves; the shell runs it as one workgroup of 128 invocations,
// invocation t the console's thread t. The forms:
// - Independent: one invocation a lane, exec its own bit. Exact where shown below.
// - SubgroupConvergent on 64-lane subgroups: each console wave one subgroup, its masks whole, every branch taken by the
//   whole wave. Exact for any program, on a device that runs 64-lane subgroups.
// - On 32-lane subgroups a wave-wide program needs the lockstep form, which only pass_lockstep makes.
//
// What every form rests on (refused by name where it is not shown):
// - v5 at launch is 128 group in every lane of both waves (areas/graphics/q75-mesh-launch-v5.md: read on this
//   machine's RDNA2 under the console's launch registers, inferred for the console's), the group's value; and every
//   mesh program reads it only as a first lane shifted right by 7 (read from all 9,282).
// - The allocation message's m0 is the same for the whole group: every invocation that sends it stores it to the one
//   group word the shell reads.
// - A barrier in control flow some invocations do not take orders only the exports and the message (no local data,
//   store, atomic or load of stored memory is reachable after it), and is emitted as nothing.
//
// The one-lane form is lane_form.h's dataflow (classes, lane-dependent branches, first-lane reads); this file adds
// what only the mesh stage has: its launch values, the allocation message, the barriers.
#include "half_form.h"
#include "lane_active.h"
#include "shell_mesh.h"
#include "trace.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace xlat::ir {

namespace {

using lane::effect_exec;
using lane::has_effect;
using lane::is_cross_lane;

struct MeshLanes final : LaneForm {
    std::string refusal; // the first reason no form is shown
    ValueId refusal_at = 0;
    bool sendmsg_ok = true;
    bool sendmsg_in_first_32 = true;
    std::vector<ValueId> dropped;
    explicit MeshLanes(const IrModule& m) : LaneForm(m) {}

    uint8_t entry_class(const IrInst& i) const override {
        switch (entry_kind(i.imm)) {
        case EntryKind::MeshGroupId:
            return C_U; // v5: group << 7 in every lane (shell_mesh.cpp)
        case EntryKind::MeshStateReg:
            return C_W;
        default:
            return LaneForm::entry_class(i);
        }
    }

    void refuse(ValueId at, const std::string& w) {
        if (refusal.empty()) {
            refusal = w;
            refusal_at = at;
        }
    }
    // The wave's number: s3[27:24] (s_bfe_u32 s3, 0x40018, or a shift right by 24).
    bool wave_index(ValueId v) const {
        v = plain(v);
        const IrInst& x = I(v);
        uint32_t off = 0, width = 0;
        if (x.op == Op::IBfeU && is_entry(plain(x.args[0]), EntryKind::MeshStateReg))
            return constant(x.args[1], off) && constant(x.args[2], width) && off == 24 && width >= 1 && width <= 8;
        return x.op == Op::ILShr && is_entry(plain(x.args[0]), EntryKind::MeshStateReg) && constant(x.args[1], off) &&
               (off & 31) == 24;
    }
    // A lane's number: v_mbcnt_hi(m, v_mbcnt_lo(m', 0)), in [0, 63] whatever the masks.
    bool lane_index(ValueId v) const {
        v = plain(v);
        const IrInst& x = I(v);
        if (x.op != Op::MbcntHi)
            return false;
        const IrInst& lo = I(plain(x.args[1]));
        uint32_t acc = 1;
        return lo.op == Op::MbcntLo && constant(lo.args[1], acc) && acc == 0;
    }
    // A thread's number in the group, wave * 64 + lane: zero only in wave 0.
    bool thread_index(ValueId v) const {
        v = plain(v);
        const IrInst& x = I(v);
        uint32_t sh = 0;
        if (x.op == Op::ILshlAdd)
            return wave_index(x.args[0]) && constant(x.args[1], sh) && (sh & 31) == 6 && lane_index(x.args[2]);
        if (x.op == Op::IAdd || x.op == Op::IOr)
            for (int k = 0; k < 2; k++) {
                const IrInst& y = I(plain(x.args[k]));
                if (y.op == Op::IShl && wave_index(y.args[0]) && constant(y.args[1], sh) && (sh & 31) == 6 &&
                    lane_index(x.args[1 - k]))
                    return true;
            }
        return false;
    }
    // The own bit of e is set only in thread 0 of the group.
    bool only_thread0(ValueId e, int depth = 0) const {
        if (depth > 16)
            return false;
        const IrInst& x = I(e);
        uint32_t z = 1;
        switch (x.op) {
        case Op::ICmp:
            return (x.sub & 15) == uint8_t(CmpPred::EQ) &&
                   ((thread_index(x.args[0]) && constant(x.args[1], z) && z == 0) ||
                    (thread_index(x.args[1]) && constant(x.args[0], z) && z == 0));
        case Op::MaskAnd:
        case Op::LAnd:
            return only_thread0(x.args[0], depth + 1) || only_thread0(x.args[1], depth + 1);
        case Op::MaskAndN2:
        case Op::MaskLaneBit:
        case Op::MaskFromLane:
        case Op::Copy:
            return only_thread0(x.args[0], depth + 1);
        default:
            return false;
        }
    }
    // True when boolean `c` can be true only in wave 0 (MaskAny(only_thread0), or a conjunction containing one).
    bool implies_wave0(ValueId c, int depth = 0) const {
        if (!c || depth > 16)
            return false;
        const IrInst& x = I(c);
        if (x.op == Op::MaskAny)
            return only_thread0(x.args[0]);
        if (x.op == Op::LAnd)
            return implies_wave0(x.args[0], depth + 1) || implies_wave0(x.args[1], depth + 1);
        if (x.op == Op::Copy)
            return implies_wave0(x.args[0], depth + 1);
        return false;
    }
    // Only wave 0 reaches block b: a dominating branch on "any lane of m on", m set only in thread 0, b on its any
    // side.
    bool wave0_only(BlockId b) const {
        for (BlockId d = b; d < idom.size() && idom[d] != ~0u; d = idom[d]) {
            const IrBlock& D = ir.blocks[d];
            if (D.term && I(D.term).op == Op::CondBranch) {
                const IrInst& br = I(D.term);
                ValueId c = br.args[0];
                bool neg = false;
                if (I(c).op == Op::LNot) {
                    neg = true;
                    c = I(c).args[0];
                }
                const BlockId any_s = neg ? cbranch_fall(br.imm) : cbranch_taken(br.imm);
                const BlockId none_s = neg ? cbranch_taken(br.imm) : cbranch_fall(br.imm);
                if (any_s != none_s && ir.blocks[any_s].preds.size() == 1 && // LF-6: by that edge only
                    implies_wave0(c) && dominates(any_s, b) && d != b)
                    return true;
            }
            if (idom[d] == d)
                break;
        }
        return false;
    }
    // The first operation reachable after barrier `id` (to the program's end) that a barrier would order against
    // another invocation's: local data, a store or an atomic, or a load of memory the program stores to. With none
    // the barrier orders nothing anyone reads or writes, and the console's pairing of barriers by count (a wave that
    // takes it pairs its next with the other wave's next) moves only barriers that order nothing either.
    ValueId memory_after(ValueId id) const {
        auto memory = [&](const IrInst& x) {
            const bool load = x.op == Op::BufLoad || x.op == Op::BufLoadFmt || x.op == Op::GlobalLoad ||
                              x.op == Op::ImgLoad || x.op == Op::ImgSample || x.op == Op::BvhIntersect ||
                              x.op == Op::SLoad || x.op == Op::SBufferLoad;
            return lane::is_store(x.op) || x.op == Op::LdsRead || x.op == Op::LdsWrite || x.op == Op::LdsAtomic ||
                   (stores && load);
        };
        std::vector<uint8_t> seen(nb(), 0);
        std::vector<BlockId> work;
        const BlockId b0 = I(id).block;
        bool after = false;
        for (ValueId v : ir.blocks[b0].body) {
            if (after && live[v] && !(I(v).flags & IF_Dead) && memory(I(v)))
                return v;
            after |= v == id;
        }
        for (BlockId s : ir.blocks[b0].succs)
            work.push_back(s);
        while (!work.empty()) {
            const BlockId x = work.back();
            work.pop_back();
            if (x >= nb() || seen[x])
                continue;
            seen[x] = 1;
            for (ValueId v : ir.blocks[x].body)
                if (live[v] && !(I(v).flags & IF_Dead) && memory(I(v)))
                    return v;
            for (BlockId s : ir.blocks[x].succs)
                work.push_back(s);
        }
        return 0;
    }
    void run() {
        run_form();
        if (unsettled)
            refuse(0, "the value classes did not settle");
        each_live([&](ValueId id) {
            const IrInst& u = I(id);
            if (u.op == Op::SendMsg) {
                if ((u.imm & 0xf) != 9) {
                    sendmsg_ok = false;
                    refuse(id, "a message other than a mesh program's MSG_GS_ALLOC_REQ");
                } else if (cls[u.args[0]] > C_W || (cls[u.args[0]] != C_U && !wave0_only(u.block))) {
                    sendmsg_ok = false;
                    refuse(id, "the allocation's counts are not shown the same for every wave that sends them");
                }
                // Packed mesh workgroups (32 in Independent, 64 in WorkgroupLockstep) run iteration 0 first and read
                // the allocation counts after it, so every SendMsg must be either group-uniform (every thread takes it)
                // or dominated by an only_thread0 gate (only thread 0 in Independent / wave 0 in Lockstep can reach
                // it).
                if (non_gu[u.block] && !wave0_only(u.block))
                    sendmsg_in_first_32 = false;
            } else if (u.op == Op::Barrier && non_gu[u.block]) {
                if (const ValueId at = memory_after(id))
                    refuse(id, std::string("a barrier inside a branch some invocations do not take, local data or a "
                                           "store after it (") +
                                   op_name(I(at).op) + ")");
                else
                    dropped.push_back(id);
            }
        });
    }
};
std::string at_text(const IrModule& ir, ValueId id, const std::string& why) {
    if (!id)
        return why;
    char at[16];
    snprintf(at, sizeof at, "+0x%x", ir.insts[id].orig_pc);
    return why + " (" + op_name(ir.insts[id].op) + " at " + at + ")";
}

} // namespace

MeshFacts mesh_facts(const IrModule& ir, const EmitOptions& opts) {
    MeshFacts out;
    MeshLanes L(ir);
    L.uniform_on = active_lane_pairs(ir);
    L.run();
    const TraceLog census_log(opts.debug.lane_pair_census, opts.debug.trace);
    if (!L.uniform_on.empty() && census_log) // what the pairs buy, per pair (trace)
        census_log.printf("lane pair census, program %u:\n%s", opts.program_id,
                          lane_pair_census(
                              L.uniform_on,
                              [&](const std::unordered_map<ValueId, ValueId>& pairs) {
                                  MeshLanes P(ir);
                                  P.uniform_on = pairs;
                                  P.run();
                                  return P.failures;
                              },
                              ir)
                              .c_str());
    WaveModeDecision& d = out.decision;
    out.sendmsg_ok = L.sendmsg_ok;
    out.sendmsg_in_first_32 = L.sendmsg_in_first_32;
    if (!L.refusal.empty()) {
        d.ok = false;
        d.refusal_reason = Reason::unsupported_construct;
        d.refusal_detail = at_text(ir, L.refusal_at, L.refusal);
        return out;
    }
    // Local data (as the compute rule, C1/C2): its hazards checked by pass_lds; the one-lane form only where that pass
    // shows every access independent of the wave's other lanes (on the console the wave's lanes run in lockstep, here
    // a subgroup's invocations need not)
    if (ir.uses_lds) {
        d.required_passes |= Pass_Lds;
        if (!(ir.passes_run & Pass_Lds)) {
            d.ok = false;
            d.refusal_reason = Reason::unsupported_construct;
            d.refusal_detail = "a local data share whose hazards no pass checked (pass_lds did not run)";
            return out;
        }
    }
    out.dropped_barriers = std::move(L.dropped);
    if (L.why.empty() && (!ir.uses_lds || ir.lds_wave_independent)) {
        d.mode = WaveMode::Independent;
        return out;
    }
    const uint32_t sg = opts.target_subgroup_size ? opts.target_subgroup_size : 32u;
    if (ir.wave == 32 || sg >= 64) {
        d.mode = WaveMode::SubgroupConvergent;
        return out;
    }
    // On 32-lane subgroups a wave64 runs as two halves (lane_form.h's half_form).
    d.mode = WaveMode::WorkgroupLockstep;
    ValueId at = 0;
    std::string why = half_form(L, d.half_local, at, &d.subgroup_early_outs, &d.zero_xchg);
    if (!why.empty()) {
        // S-4: retry two-halves proof in half_mode (C_H half-uniform class & skip-guard presence).
        MeshLanes H(ir);
        H.half_mode = true;
        H.uniform_on = active_lane_pairs(ir, nullptr, /*half_mode=*/true);
        H.run();
        if (H.refusal.empty()) {
            std::vector<ValueId> h_hl, h_zx;
            ValueId h_at = 0;
            uint32_t h_eo = 0;
            if (half_form(H, h_hl, h_at, &h_eo, &h_zx).empty()) {
                why.clear();
                d.half_local = std::move(h_hl);
                d.zero_xchg = std::move(h_zx);
                d.subgroup_early_outs = h_eo;
                out.dropped_barriers = std::move(H.dropped);
                out.sendmsg_in_first_32 = H.sendmsg_in_first_32;
            }
        }
    }
    if (!why.empty()) {
        d.ok = false;
        d.refusal_reason = Reason::unsupported_construct;
        d.refusal_detail = "a wave-wide mesh program on 32-lane subgroups: " + at_text(ir, at, why);
    }
    return out;
}

WaveModeDecision choose_wave_mode_mesh(const IrModule& ir, const EmitOptions& opts) {
    WaveModeDecision d = mesh_facts(ir, opts).decision;
    const TraceLog form_log(opts.debug.mesh_form, opts.debug.trace);
    if (form_log) // the census: each program's form (trace)
        form_log.printf("mesh form %u %s\n", opts.program_id,
                        !d.ok                                   ? "refused"
                        : d.mode == WaveMode::Independent       ? "one-lane"
                        : d.mode == WaveMode::WorkgroupLockstep ? "halves"
                                                                : "subgroup");
    return d;
}

} // namespace xlat::ir
