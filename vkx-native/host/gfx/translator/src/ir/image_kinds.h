// What an image sample kind asks for, of the IR alone (the image writer's spv_image.h and the descriptor plan read it).
#pragma once

#include "ir.h"

namespace xlat::ir::image {

struct SampleSpec {
    bool gather = false, o = false, c = false, d = false, l = false, cl = false, b = false, get_lod = false;
    bool imp = false; // implicit derivatives (S3): the pixel quad's
};

inline SampleSpec sample_spec(ImgSampleKind k) {
    SampleSpec r;
    switch (k) {
    case ImgSampleKind::Sample:
        r.imp = true;
        break;
    case ImgSampleKind::SampleB:
        r.imp = r.b = true;
        break;
    case ImgSampleKind::SampleO:
        r.imp = r.o = true;
        break;
    case ImgSampleKind::GetLod:
        r.imp = r.get_lod = true;
        break;
    case ImgSampleKind::SampleL:
        r.l = true;
        break;
    case ImgSampleKind::SampleLZ:
        break;
    case ImgSampleKind::SampleCLZ:
        r.c = true;
        break;
    case ImgSampleKind::SampleD:
        r.d = true;
        break;
    case ImgSampleKind::SampleDCL:
        r.d = r.cl = true;
        break;
    case ImgSampleKind::Gather4LZ:
        r.gather = true;
        break;
    case ImgSampleKind::Gather4LZO:
        r.gather = r.o = true;
        break;
    case ImgSampleKind::Gather4L:
        r.gather = r.l = true;
        break;
    case ImgSampleKind::Gather4LO:
        r.gather = r.o = r.l = true;
        break;
    }
    return r;
}

// An image access that picks the image type it reads or writes through by its descriptor's numeric class: a load, a
// store, a gather, an atomic that acts the same on either sign (a 32-bit add, or, compare-swap).
inline bool picks_type_by_class(const IrInst& ins) {
    switch (ins.op) {
    case Op::ImgLoad:
    case Op::ImgStore:
        return true;
    case Op::ImgSample:
        return sample_spec(ImgSampleKind(ins.sub)).gather;
    case Op::ImgAtomic: {
        const AtomicOp aop = AtomicOp(ins.sub);
        const bool is_cmp = aop == AtomicOp::CmpSwap;
        const bool wide = !is_cmp && img_meta_dmask(ins.imm) == 0x3;
        return !wide && (aop == AtomicOp::Add || aop == AtomicOp::Or || is_cmp);
    }
    default:
        return false;
    }
}

} // namespace xlat::ir::image
