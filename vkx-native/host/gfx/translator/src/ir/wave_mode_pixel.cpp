// The pixel stage's wave-mode rule (wave_mode.h's choose_wave_mode_pixel; owner e-image, paired with pass_quad).
#include "pass_quad.h"
#include "wave_mode.h"

#include <cstdio>
#include <string>

namespace xlat::ir {

// A pixel program is the console's wave of one quad (design
// section 3), every cross-lane form taken over the quad (is_quad_model), never over the device's subgroup: no subgroup
// size is asked and no workgroup exchange exists. The mode is independent (a mask per lane) where no mask reaches a
// scalar, or where pass_quad has resolved every such mask's bits past the quad; otherwise convergent, where a mask is
// an integer whose bits past the quad are the console's by construction (a quad ballot puts 0 there, -1 puts 1, the
// mask operations carry them). A lane's data read from another lane (which past the quad is a lane never launched)
// is refused by name until pass_quad proves it (pass_quad.h).
WaveModeDecision choose_wave_mode_pixel(const IrModule& ir, const EmitOptions& opts) {
    (void)opts;
    WaveModeDecision out;
    ValueId at = 0;
    std::string why;
    bool needs_identity = false;
    if (!quad_screen(ir, at, why, &needs_identity)) {
        out.ok = false;
        out.refusal_reason = Reason::unsupported_construct;
        char at_pc[16];
        snprintf(at_pc, sizeof at_pc, " at +0x%x", ir.insts[at].orig_pc);
        out.refusal_detail = op_name(ir.insts[at].op) + std::string(at_pc) + ": " + why;
        return out;
    }
    // a read past the quad inside a reduction gives its identity only through the pass's flags
    if (needs_identity)
        out.required_passes |= Pass_Quad;
    const bool proven = (ir.passes_run & Pass_Quad) && ir.quad_sound;
    const std::vector<uint8_t> live = compute_live_values(ir, !ir.compute_shell);
    for (BlockId b : ir.rpo) {
        if (ir.blocks[b].dead)
            continue;
        for (ValueId id : ir.blocks[b].body) {
            const IrInst& ins = ir.insts[id];
            if ((ins.flags & IF_Dead) || !live[id])
                continue;
            switch (ins.op) {
            // the independent form takes these over the quad where pass_quad knows the outside bits (spv_wave.cpp)
            case Op::MaskAny:
            case Op::MaskPopCount:
            case Op::MaskFirstOne:
                if (!proven || !(ins.flags & (IF_QuadOutsideZero | IF_QuadOutsideOne)))
                    out.mode = WaveMode::SubgroupConvergent;
                break;
            case Op::MaskLo:
            case Op::MaskHi:
            case Op::MaskEq:
            case Op::MaskNe:
                out.mode = WaveMode::SubgroupConvergent;
                break;
            default:
                break;
            }
        }
    }
    return out;
}

} // namespace xlat::ir
