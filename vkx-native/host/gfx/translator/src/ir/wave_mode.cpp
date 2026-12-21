// Per-stage WaveMode selection (contract in wave_mode.h).
// Each stage's function below is owned by that stage's shell owner:
//   - choose_wave_mode_vertex()       -> e-int
//   - choose_wave_mode_pixel()        -> e-image
//   - choose_wave_mode_compute()      -> ir-lds
//   - choose_wave_mode_mesh()         -> e-mesh (wave_mode_mesh.cpp)
//   - choose_wave_mode_compute_test() -> IR Lead (Neon)
//   - choose_wave_mode_default()      -> IR Lead (Neon)
#include "wave_mode.h"

#include "pass_quad.h"

#include <cstdio>

namespace xlat::ir {

namespace {

bool is_liveness_root_op(const IrInst& ins) {
    if (ins.ty == Ty::Void)
        return true;
    switch (ins.op) {
    case Op::BufStore:
    case Op::BufStoreFmt:
    case Op::BufAtomic:
    case Op::GlobalStore:
    case Op::GlobalAtomic:
    case Op::LdsWrite:
    case Op::LdsAtomic:
    case Op::ImgStore:
    case Op::ImgAtomic:
    case Op::MovRelWrite:
    case Op::Export:
    case Op::Barrier:
    case Op::SendMsg:
    case Op::VertexFetch:
    case Op::SetRegMode:
    case Op::Call:
    case Op::Branch:
    case Op::CondBranch:
    case Op::Return:
        return true;
    default:
        return false;
    }
}

} // namespace

bool module_has_memory_store(const IrModule& ir, bool include_lds) {
    auto block_has_store = [&](BlockId b) -> bool {
        for (ValueId id : ir.blocks[b].body) {
            const IrInst& ins = ir.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            switch (ins.op) {
            case Op::BufStore:
            case Op::BufStoreFmt:
            case Op::BufAtomic:
            case Op::GlobalStore:
            case Op::GlobalAtomic:
            case Op::ImgStore:
            case Op::ImgAtomic:
                return true;
            case Op::LdsWrite:
            case Op::LdsAtomic:
                if (include_lds)
                    return true;
                break;
            default:
                break;
            }
        }
        return false;
    };
    for (BlockId b : ir.rpo)
        if (!ir.blocks[b].dead && block_has_store(b))
            return true;
    for (const OutlinedFn& fn : ir.outlined)
        for (BlockId b : fn.blocks)
            if (block_has_store(b))
                return true;
    return false;
}

std::vector<uint8_t> compute_live_values(const IrModule& ir, bool include_shell_returns) {
    const size_t ni = ir.insts.size();
    std::vector<uint8_t> live(ni, 0);
    std::vector<ValueId> work;
    work.reserve(ni / 4 + 16);

    auto mark = [&](ValueId v) {
        if (v && v < ni && !live[v]) {
            live[v] = 1;
            work.push_back(v);
        }
    };

    for (BlockId b : ir.rpo) {
        const IrBlock& B = ir.blocks[b];
        if (B.dead)
            continue;
        for (ValueId id : B.body) {
            const IrInst& ins = ir.insts[id];
            if (!(ins.flags & IF_Dead) && is_liveness_root_op(ins))
                mark(id);
        }
        if (B.term)
            mark(B.term);
    }
    if (include_shell_returns) {
        for (const ShellReturnState& sr : ir.shell_returns) {
            mark(sr.exec);
            mark(sr.scc);
            for (const auto& [r, v] : sr.regs)
                mark(v);
        }
    }

    while (!work.empty()) {
        const ValueId id = work.back();
        work.pop_back();
        const IrInst& ins = ir.insts[id];
        if (ins.flags & IF_Dead)
            continue;
        if (ins.op == Op::Phi) {
            for (size_t k = 0; k < ins.extra.size(); k += 2)
                mark(ins.extra[k]);
        } else {
            for (int k = 0; k < 4; k++)
                mark(ins.args[k]);
            for (ValueId v : ins.extra)
                mark(v);
        }
    }
    return live;
}

std::vector<uint8_t> compute_body_used_values(const IrModule& ir) {
    const size_t ni = ir.insts.size();
    std::vector<uint8_t> used_in_body(ni, 0);
    for (BlockId b : ir.rpo) {
        const IrBlock& B = ir.blocks[b];
        if (B.dead)
            continue;
        for (ValueId pid : B.phis) {
            if (ir.insts[pid].flags & IF_Dead)
                continue;
            const auto& ex = ir.insts[pid].extra;
            for (size_t k = 0; k < ex.size(); k += 2)
                if (ex[k] < ni)
                    used_in_body[ex[k]] = 1;
        }
        for (ValueId id : B.body) {
            const IrInst& ins = ir.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            for (int k = 0; k < 4; k++)
                if (ins.args[k] < ni)
                    used_in_body[ins.args[k]] = 1;
            for (ValueId v : ins.extra)
                if (v < ni)
                    used_in_body[v] = 1;
        }
        if (B.term) {
            const IrInst& tm = ir.insts[B.term];
            for (int k = 0; k < 4; k++)
                if (tm.args[k] < ni)
                    used_in_body[tm.args[k]] = 1;
            for (ValueId v : tm.extra)
                if (v < ni)
                    used_in_body[v] = 1;
        }
    }
    return used_in_body;
}

WaveModeDecision choose_wave_mode_default(const IrModule& ir, const EmitOptions& opts) {
    WaveModeDecision out;
    if (ir.pass_refusal.reason != Reason::none) {
        out.ok = false;
        out.refusal_reason = ir.pass_refusal.reason;
        out.refusal_detail = ir.pass_refusal.detail;
        return out;
    }
    const bool test_shell = ir.compute_shell && !opts.test_stage_rule;
    const uint32_t sg = opts.target_subgroup_size ? opts.target_subgroup_size : 32u;
    const bool supports_wg_sync = (ir.stage == Stage::compute || ir.stage == Stage::mesh || test_shell);
    const uint64_t threads = test_shell ? uint64_t(ir.wave) : uint64_t(ir.group[0]) * ir.group[1] * ir.group[2];
    const bool one_wave_group =
        (test_shell || ir.stage == Stage::compute) && threads > 0 && threads <= uint64_t(ir.wave);
    const bool has_lockstep = (ir.passes_run & Pass_Lockstep) != 0;
    const bool lds_checked = (ir.passes_run & Pass_Lds) != 0;
    const bool lds_indep = !ir.uses_lds || (lds_checked && ir.lds_wave_independent);

    const std::vector<uint8_t> live = compute_live_values(ir, /*include_shell_returns=*/!opts.test_stage_rule);
    bool needs_wave = false;
    bool has_non_gu_barrier = has_lockstep && ir.lockstep_has_non_gu_barrier;
    for (BlockId b : ir.rpo) {
        if (ir.blocks[b].dead)
            continue;
        for (ValueId id : ir.blocks[b].body) {
            const IrInst& ins = ir.insts[id];
            if ((ins.flags & IF_Dead) || !live[id])
                continue;
            switch (ins.op) {
            case Op::MaskBfm:
                // X2-2: Independent MaskBfm uses quad_corner() in pixel and lane_id() in compute_shell;
                // other non-compute_shell stages have no v_lane so force a wave mode there.
                if (!test_shell && ir.stage != Stage::pixel)
                    needs_wave = true;
                break;
            case Op::MaskAny: {
                bool c = false;
                if (ir.is_const_mask(ins.args[0], c))
                    break;
                // Pixel quad contract (ir.h): in native pixel, MaskAny whose outside-quad bits are not resolved by
                // pass_quad must run with full integer Ty::Mask (SubgroupConvergent) so ~mask bits 4..wave-1 survive.
                if (ir.stage == Stage::pixel && !test_shell) {
                    if (!(ins.flags & (IF_QuadOutsideZero | IF_QuadOutsideOne)))
                        needs_wave = true;
                } else if (!has_lockstep || !(ins.flags & IF_PerLane)) {
                    // Independent is sound for a non-constant MaskAny iff Pass_Lockstep proved Case 1 (IF_PerLane);
                    // without that proof (whether or not pass_lockstep ran), force a wave mode (closes C-3).
                    needs_wave = true;
                }
                break;
            }
            case Op::Barrier:
                if (ins.sub == Barrier_Subgroup) {
                    needs_wave = true;
                    if (ir.wave == 64 && sg < 64 && !ir.blocks[b].group_uniform)
                        has_non_gu_barrier = true;
                }
                break;
            case Op::ReadFirstLane:
            case Op::ReadLane:
            case Op::WriteLane:
            case Op::Dpp16:
            case Op::Dpp8:
            case Op::PermLaneX16:
            case Op::DsSwizzle:
            case Op::DsBpermute:
            case Op::MaskLo:
            case Op::MaskHi:
            case Op::MaskPopCount:
            case Op::MaskFirstOne:
            case Op::MaskWqm:
            case Op::MaskEq:
            case Op::MaskNe:
            case Op::WorkgroupAny:
                needs_wave = true;
                break;
            case Op::Call:
                if (ins.imm < ir.outlined.size() && ir.outlined[ins.imm].has_cross_lane)
                    needs_wave = true;
                break;
            default:
                break;
            }
        }
    }
    if (has_lockstep)
        out.required_passes |= Pass_Lockstep;

    if (!needs_wave && lds_indep && !has_non_gu_barrier) {
        out.mode = WaveMode::Independent;
        return out;
    }
    if (!supports_wg_sync) {
        if (has_non_gu_barrier) {
            out.ok = false;
            out.refusal_reason = Reason::unsupported_construct;
            out.refusal_detail = "Op::Barrier in non-GU control flow on non-workgroup stage";
            return out;
        }
        out.mode = WaveMode::SubgroupConvergent;
        return out;
    }
    if (ir.wave == 32 || sg >= 64) {
        if (has_non_gu_barrier && !one_wave_group) {
            // K-5: refuse directly at sg >= wave rather than falling into 32-lane WorkgroupLockstep.
            out.ok = false;
            out.refusal_reason = Reason::unsupported_construct;
            out.refusal_detail = "workgroup barrier in non-group-uniform control flow at subgroup >= wave";
            return out;
        }
        out.mode = WaveMode::SubgroupConvergent;
        return out;
    }
    // K-4: wave64 at sg < 64 always runs as WorkgroupLockstep (never SubgroupConvergent).
    out.mode = WaveMode::WorkgroupLockstep;
    // K-6: multi-wave WorkgroupLockstep with unlowered lockstep regions is refused by name here (and by spv_wave.cpp).
    // One-wave compute groups (C3) need no regions.
    if (!one_wave_group && has_lockstep && (!ir.regions.empty() || !ir.lockstep_non_gu_xchg_blocks.empty())) {
        out.ok = false;
        out.refusal_reason = Reason::unsupported_construct;
        out.refusal_detail = !ir.lockstep_region_reason.empty() ? ir.lockstep_region_reason
                                                                : ("workgroup-lockstep regions are not yet lowered (" +
                                                                   std::to_string(ir.regions.size()) + " regions)");
        return out;
    }
    return out;
}

WaveModeDecision choose_wave_mode_compute_test(const IrModule& ir, const EmitOptions& opts) {
    WaveModeDecision out;
    if (ir.pass_refusal.reason != Reason::none) {
        out.ok = false;
        out.refusal_reason = ir.pass_refusal.reason;
        out.refusal_detail = ir.pass_refusal.detail;
        return out;
    }
    const bool has_lockstep = (ir.passes_run & Pass_Lockstep) != 0;
    // In compute_shell, shell_returns reads MaskLo/MaskHi solely for SGPR mask writeback; distinguish body uses
    // (which need wave-wide mask words) from shell_returns-only writebacks (which Independent handles per lane).
    const std::vector<uint8_t> used_in_body = compute_body_used_values(ir);

    const std::vector<uint8_t> live = compute_live_values(ir);
    bool needs_wave = false;
    for (BlockId b : ir.rpo) {
        if (ir.blocks[b].dead)
            continue;
        for (ValueId id : ir.blocks[b].body) {
            const IrInst& ins = ir.insts[id];
            if ((ins.flags & IF_Dead) || !live[id])
                continue;
            switch (ins.op) {
            case Op::ReadFirstLane:
                // Single-block straight-line form tests (u2_valu_int, without Pass_Uniformity) run with uniform harness
                // inputs so they stay Independent on llvmpipe (sg=8); whenever Pass_Uniformity ran (so uniform reads
                // were already collapsed, U2-7) or the CFG has >1 block / Phis, a surviving ReadFirstLane MUST run in
                // a wave mode so it picks the lowest active lane instead of the current lane.
                if ((ir.passes_run & Pass_Uniformity) || ir.blocks.size() > 1 || !ir.blocks[b].phis.empty())
                    needs_wave = true;
                break;
            case Op::MaskLo:
            case Op::MaskHi:
                if (id < used_in_body.size() && used_in_body[id])
                    needs_wave = true;
                break;
            case Op::MaskAny: {
                bool c = false;
                if (has_lockstep && !ir.is_const_mask(ins.args[0], c) && !(ins.flags & IF_PerLane))
                    needs_wave = true;
                break;
            }
            case Op::Barrier:
                if (ins.sub == Barrier_Subgroup)
                    needs_wave = true;
                break;
            case Op::ReadLane:
            case Op::WriteLane:
            case Op::Dpp16:
            case Op::Dpp8:
            case Op::PermLaneX16:
            case Op::DsSwizzle:
            case Op::DsBpermute:
            case Op::MaskPopCount:
            case Op::MaskFirstOne:
            case Op::MaskWqm:
            case Op::MaskEq:
            case Op::MaskNe:
            case Op::WorkgroupAny:
                needs_wave = true;
                break;
            case Op::Call:
                if (ins.imm < ir.outlined.size() && ir.outlined[ins.imm].has_cross_lane)
                    needs_wave = true;
                break;
            default:
                break;
            }
        }
    }
    if (has_lockstep)
        out.required_passes |= Pass_Lockstep;
    if ((ir.passes_run & Pass_Lds) && ir.uses_lds && !ir.lds_wave_independent) {
        out.required_passes |= Pass_Lds;
        needs_wave = true;
    }
    if (!needs_wave) {
        out.mode = WaveMode::Independent;
        return out;
    }
    const uint32_t sg = opts.target_subgroup_size ? opts.target_subgroup_size : 32u;
    // X2-1 / K-4: Keep wave64 on sg < 64 out of SubgroupConvergent (which asks RTX 5080 for 64-lane subgroups).
    if (ir.wave == 32 || sg >= 64)
        out.mode = WaveMode::SubgroupConvergent;
    else
        out.mode = WaveMode::WorkgroupLockstep;
    return out;
}

// --- Stage-owned choosers (each shell owner narrows its own function below against today's proven stage rules) ---

// Owner: e-int (Stage::vertex, Stage::export_vertex, Stage::geometry)
// choose_wave_mode_vertex: wave_mode_vertex.cpp (e-int).

// choose_wave_mode_pixel: wave_mode_pixel.cpp (e-image).

// choose_wave_mode_mesh: wave_mode_mesh.cpp (e-mesh).

WaveModeDecision choose_wave_mode(const IrModule& ir, const EmitOptions& opts) {
    if (ir.pass_refusal.reason != Reason::none) {
        WaveModeDecision out;
        out.ok = false;
        out.refusal_reason = ir.pass_refusal.reason;
        out.refusal_detail = ir.pass_refusal.detail;
        return out;
    }
    if (ir.compute_shell && !opts.test_stage_rule)
        return choose_wave_mode_compute_test(ir, opts);
    switch (ir.stage) {
    case Stage::vertex:
    case Stage::export_vertex:
    case Stage::geometry:
        return choose_wave_mode_vertex(ir, opts);
    case Stage::pixel:
        return choose_wave_mode_pixel(ir, opts);
    case Stage::compute:
        return choose_wave_mode_compute(ir, opts);
    case Stage::mesh:
        return choose_wave_mode_mesh(ir, opts);
    }
    return choose_wave_mode_default(ir, opts);
}

WaveMode choose_default_wave_mode(const IrModule& ir, const EmitOptions& opts) {
    return choose_wave_mode(ir, opts).mode;
}

} // namespace xlat::ir
