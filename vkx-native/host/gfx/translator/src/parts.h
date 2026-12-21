// The container parts a translation reads besides the machine code: the packed root signature (PRIV) and the input
// and output signatures (ISG1, OSG1).
//
// PRIV is decoded as the game decodes it (gfxRootSignature_UnpackSerialize 0x1455ac630, ported from
// native/areas/graphics/root_signature.py, which checks itself against the game's function); only what places the
// root arguments is kept: the key `flags | id << 16` and the kind of every parameter dword in root order (q41: a
// table is one dword, a root SRV or UAV two, constants one per value, then the resource-heap and sampler-heap dwords
// when flags 0x400 and 0x800 ask).
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace xlat {

enum class ArgKind : uint8_t { table, view_lo, view_hi, constant, res_heap, smp_heap };
const char* arg_kind_name(ArgKind k);

enum class SlotKind : uint8_t { unknown, srv, uav, cbv, sampler };

struct RootSig {
    uint32_t key = 0; // flags | id << 16, the game's cache key (PRIV data + 3)
    uint16_t flags = 0, id = 0;
    uint32_t nparams = 0;
    std::vector<ArgKind> dwords; // P[0..n): the kind of each parameter dword, in root order
    // Each descriptor table, in root order: how many of its slots are SRVs, UAVs, CBVs and samplers. A table's slots
    // are its SRVs, then its UAVs, then its CBVs, then its samplers, one each (areas/graphics/q38, "A table slot's
    // kind").
    struct Table {
        uint32_t dword = 0; // its index in `dwords`
        uint32_t srv = 0, uav = 0, cbv = 0, sampler = 0;
        uint8_t space = 0;          // D3D12 register space for this table's ranges
        std::vector<uint32_t> regs; // D3D12 shader register number for each slot (same order: srv, uav, cbv, sampler)

        SlotKind kind(uint32_t index) const {
            return index < srv                         ? SlotKind::srv
                   : index < srv + uav                 ? SlotKind::uav
                   : index < srv + uav + cbv           ? SlotKind::cbv
                   : index < srv + uav + cbv + sampler ? SlotKind::sampler
                                                       : SlotKind::unknown;
        }
    };
    std::vector<Table> tables;
    // Each root view (a root SRV or UAV: two dwords, view_lo then view_hi), in root order: whether it is a UAV.
    struct View {
        uint32_t dword = 0; // its view_lo's index in `dwords`
        bool uav = false;
    };
    std::vector<View> views;
};

// Decodes a PRIV part (its data, starting dc e2). Returns false with `why` set when it does not parse.
bool parse_root_signature(std::span<const uint8_t> priv, RootSig& out, std::string& why);

// DXIL PSV0 resource binding entry (DxilPipelineStateValidation.h PSVResourceBindInfo1).
enum class PsvResourceKind : uint8_t {
    invalid = 0,
    texture_1d = 1,
    texture_2d = 2,
    texture_2d_ms = 3,
    texture_3d = 4,
    texture_cube = 5,
    texture_1d_array = 6,
    texture_2d_array = 7,
    texture_2d_ms_array = 8,
    texture_cube_array = 9,
    typed_buffer = 10,
    raw_buffer = 11,
    structured_buffer = 12,
    cbuffer = 13,
    sampler = 14,
    tbuffer = 15,
    rt_acceleration_structure = 16,
};

struct PsvResource {
    SlotKind slot_kind = SlotKind::unknown; // mapped from PSVResourceType (1=sampler, 2=cbv, 3..5=srv, 6..9=uav)
    PsvResourceKind kind = PsvResourceKind::invalid;
    uint32_t space = 0;
    uint32_t lower = 0;
    uint32_t upper = 0;
    uint32_t flags = 0;
};

// Parses the PSV0 resource binding table. Returns false if the part has no resource table (leaving `out` empty).
bool parse_psv0_resources(std::span<const uint8_t> psv, std::vector<PsvResource>& out);

// One element of ISG1 or OSG1 (the DXBC v1 signature with min-precision field).
struct SigElement {
    std::string semantic;
    uint32_t index = 0;
    uint32_t system_value = 0;   // D3D_NAME: 0 arbitrary, 1 position, 6 vertex id, 64 target, ...
    uint32_t component_type = 0; // 1 uint32, 2 sint32, 3 float32
    uint32_t reg = 0;
    uint8_t mask = 0, rw_mask = 0;
    uint32_t min_precision = 0;
    uint32_t stream = 0;
};

bool parse_signature(std::span<const uint8_t> part, std::vector<SigElement>& out, std::string& why);

// One slot of the console's interpolated parameters, as the program's FSSM header lists them: a vertex or mesh
// program's `exp param<N>` (table at +0x1dc, count at +0x29c, 6 bytes a slot) or a pixel program's `v_interp
// attr<N>` (table at +0x138, count at +0x238, 8 bytes a slot), N the slot's position. The console numbers only what
// the table lists: a pixel input the program never reads has no slot, and two 16-bit registers can share one (local/
// native/picture/lens/report.md: both rules over all 23,631 vertex, mesh and pixel programs).
struct ParamSlot {
    uint8_t kind = 0;    // 6 a user value, 7 a clip or cull distance
    uint8_t reg_lo = 0;  // the signature register the slot carries (in channels x and y when packed)
    int16_t reg_hi = -1; // packed: the second register, in channels z and w (-1: none)
    bool packed = false; // two 16-bit registers: each channel word holds two halves, x.lo x.hi y.lo y.hi the first
                         // register's components 0 to 3, z and w the second's
};

// The slot table of a vertex or mesh program (`pixel` false, its OSG1) or a pixel program (`pixel` true, its ISG1)
// from its FSSM payload. An empty table with no error: the payload lists no slot. False with `why` when the table
// does not fit the payload or names a register the signature lacks.
bool param_slots(std::span<const uint8_t> fssm, bool pixel, const std::vector<SigElement>& sig,
                 std::vector<ParamSlot>& out, std::string& why);

} // namespace xlat
