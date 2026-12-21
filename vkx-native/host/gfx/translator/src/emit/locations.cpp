// Stage linking (design section 4): the fixed location table and description elements.
#include "emit.h"
#include "parts.h"

#include <string>

namespace xlat {

int location_of(const std::string& semantic, uint32_t index) {
    // One fixed table (design section 4, "Stage linking"): both sides derive the location from the semantic, so
    // separately translated stages agree without a link step. It holds every semantic of the corpus's vertex and mesh
    // outputs and pixel inputs (37 names; at most 23 in one signature), in 29 locations (0..28): TEXCOORD0..13 (0..13)
    // and COLOR0..1 (14..15) stay under RADV's 16-location geometry-input limit (maxGeometryInputComponents = 64) so
    // rect-list stages (VS_Blit / splash and all 415 COLOR0/COLOR1 rect-eligible VS) never exceed location 15;
    // TEXCOORD14..24 follow at 16..26 and COLOR2..3 at 27..28, leaving max_location <= 28 (<= 116 user components) so
    // even with all built-in inputs (up to 10 components) or vertex/mesh built-in outputs (Position + up to 4
    // clip/cull = 8) no module can exceed maxFragmentInputComponents / maxVertexOutputComponents (128,
    // VUID-RuntimeSpirv-Location-06272). The eight rarest share 25..28 with semantics they never co-occur with in any
    // corpus signature (verified over all 24,216 signatures and tests/shells.py GROUPS).
    if (semantic == "TEXCOORD" && index < 14)
        return int(index);
    if (semantic == "COLOR" && index < 2)
        return 14 + int(index); // 14, 15
    if (semantic == "TEXCOORD" && index < 25)
        return 16 + int(index - 14); // 16..26
    if (semantic == "COLOR" && index < 4)
        return 27 + int(index - 2); // 27, 28
    if (semantic == "NORMAL" && index == 0)
        return 26;
    if (semantic == "NORMAL" && index == 1)
        return 25;
    if (semantic == "NORMAL" && index == 2)
        return 25;
    if (semantic == "TANGENT" && index == 0)
        return 27;
    if (semantic == "TANGENT" && index == 1)
        return 28;
    if (semantic == "POSITION" && index == 0)
        return 28;
    if (semantic == "POSITION" && index == 1)
        return 28;
    if (semantic == "InstanceID" && index == 0)
        return 27;
    return -1;
}

Element sig_element(const SigElement& e, uint32_t loc) {
    Element x;
    x.semantic = e.semantic;
    x.semantic_index = e.index;
    x.reg = e.reg;
    x.mask = e.mask;
    x.component_type = uint8_t(e.component_type);
    x.location = loc;
    return x;
}

} // namespace xlat
