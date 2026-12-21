//! The script natives that our own features call, by id, with their argument and return cells.
//! `hle::natives` finds each handler in the mapped image by its id. No address is kept here.
//! Each id is in the catalogue (`tables::natives`), which checks the handler body.

use crate::tables::natives::Kind::{self, Bool, Buffer, Entity, Float, Int, Vector};

/// The first bytes of the handler of [`Native::Ped`], the hook site. The detour moves them.
pub const DISPLACED: &[u8] = &[0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30];

/// A native of ours: its id, its argument kinds and its return kinds.
pub struct Own {
    pub native: Native,
    pub id: u64,
    pub args: &'static [Kind],
    pub ret: &'static [Kind],
}

impl Own {
    /// The argument cells.
    pub fn argc(&self) -> usize {
        self.args.iter().map(|k| k.cells()).sum()
    }

    /// The return cells.
    pub fn retc(&self) -> usize {
        self.ret.iter().map(|k| k.cells()).sum()
    }
}

/// The buffers that the cash read passes: the inventory's zero guid, the item's guid, and the
/// item's record, whose quantity is at +0x30.
const GUID_BYTES: usize = 64;
const RECORD_BYTES: usize = 128;
/// The buffers of the ground probe: the height found, and the surface normal.
const GROUND_BYTES: usize = 16;
/// The buffers of the road nodes: one 32-bit value (the heading, the link count), and a node's
/// position (x, y, z and the node's flag word).
pub const NODE_VALUE_BYTES: usize = 4;
pub const NODE_POSITION_BYTES: usize = 16;

macro_rules! own {
    ($( $name:ident: $id:literal, [$($arg:expr),*] -> [$($ret:expr),*]; )*) => {
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        #[repr(usize)]
        pub enum Native { $( $name, )* }
        /// Indexed by [`Native`].
        pub const OWN: &[Own] = &[ $( Own { native: Native::$name, id: $id,
            args: &[$($arg),*], ret: &[$($ret),*] }, )* ];
    };
}

own! {
    Ped: 0x6471_f11f_f69d_8a77, [] -> [Entity];
    Frame: 0x030e_ff3e_8820_56a7, [] -> [Int];
    Thread: 0x9410_969f_aaad_a3cb, [] -> [Int];
    Vehicle: 0xe5d1_5782_9f6b_52fe, [Entity, Int] -> [Entity];
    Exists: 0xd1f0_e988_2bd4_2914, [Entity] -> [Bool];
    Coords: 0x6c66_0bb2_5792_a0f9, [Entity, Bool] -> [Vector];
    Heading: 0x91d0_aaf8_3dcf_226a, [Entity] -> [Float];
    Collision: 0x9d5f_cc36_f5c8_df0e, [Vector] -> [];
    SetCoords: 0xf9f5_fd94_f97b_c258, [Entity, Vector, Int, Int, Bool, Bool, Float] -> [];
    SetHeading: 0xba3b_9ae4_30d4_63f9, [Entity, Float] -> [];
    WaypointActive: 0x3954_a11b_dfd4_e440, [] -> [Bool];
    WaypointCoords: 0x3c08_78c4_d64c_f2f8, [] -> [Vector];
    Ground: 0x9ce6_1954_d5d6_3565, [Vector, Buffer(GROUND_BYTES), Buffer(GROUND_BYTES)] -> [Bool];
    Loaded: 0xad46_30a3_414e_9ff6, [Entity] -> [Bool];
    Inventory: 0x5c09_919c_ec2d_cb5d, [Entity] -> [Int];
    Guid: 0xe7a3_7576_7792_02c1, [Int, Buffer(GUID_BYTES), Int, Int, Buffer(GUID_BYTES)] -> [Bool];
    Item: 0x3b54_6f76_68ff_1710, [Int, Buffer(GUID_BYTES), Buffer(RECORD_BYTES)] -> [Bool];
    Fixed: 0x562e_51a9_867e_ed7d, [Entity] -> [];
    Engine: 0x74b9_ab10_7423_a466, [Entity, Float] -> [];
    Body: 0x0d73_985f_aa33_551b, [Entity, Float] -> [];
    Tank: 0x1c41_36b3_954d_6e71, [Entity, Float] -> [];
    Dirt: 0x116e_a2f5_8a73_cb9f, [Entity, Float] -> [];
    SetWeather: 0x01f6_a4a5_a6e8_b0e5, [Int, Bool, Bool, Int, Float, Bool, Int] -> [];
    ClearWeather: 0xece1_b516_27a2_01a3, [] -> [];
    Invincible: 0x3bd9_0347_5a3c_78c9, [Entity, Bool] -> [];
    // The natives of the script engine's own library (`hle::cheats::script::own`).
    // The script camera: a camera handle is one i32 cell, -1 when the create fails.
    // CREATE_CAM(name hash, active).
    CreateCam: 0x15b9_93b9_a832_0786, [Int, Bool] -> [Int];
    // DESTROY_CAM(camera, every script handler): false finds the camera only in the calling
    // script thread; true finds it in every script thread.
    DestroyCam: 0x2802_aeba_b198_1f49, [Int, Bool] -> [];
    // DOES_CAM_EXIST(camera).
    CamExists: 0x89b0_28fb_eac5_2ba8, [Int] -> [Bool];
    // SET_CAM_ACTIVE(camera, active).
    SetCamActive: 0x9ec7_ff37_78d6_a435, [Int, Bool] -> [];
    // SET_CAM_COORD(camera, position, flag); the flag is 0 in our calls.
    SetCamCoord: 0x611b_6219_0611_82be, [Int, Vector, Bool] -> [];
    // SET_CAM_ROT(camera, rotation in radians, rotation order 0 to 5, flag).
    SetCamRot: 0xf528_78e6_9c20_597e, [Int, Vector, Int, Bool] -> [];
    // SET_CAM_FOV(camera, degrees from 1 to 130).
    SetCamFov: 0x7726_2bd6_d899_91a6, [Int, Float] -> [];
    // RENDER_SCRIPT_CAMS(render, ease, ease time in ms, p3, p4, p5). It adds or removes the
    // calling script thread in the director's list: only that thread can stop it.
    RenderCams: 0x1b6b_d1b0_ccd7_ee98, [Bool, Bool, Int, Bool, Bool, Int] -> [];
    // SET_FOCUS_POS_AND_VEL(position, velocity): the streaming focus. Global state.
    Focus: 0x99ba_bf1d_da09_1077, [Vector, Vector] -> [];
    // CLEAR_FOCUS(): the focus follows the player again.
    ClearFocus: 0x1b6c_1041_7933_5083, [] -> [];
    // PAUSE_CLOCK(paused). The pause belongs to the calling script thread and ends with it.
    PauseClock: 0x6d40_c881_b2e5_a6f3, [Bool] -> [];
    // FREEZE_ENTITY_POSITION(entity, frozen).
    Freeze: 0x294e_68ab_8261_0485, [Entity, Bool] -> [];
    // SET_ENTITY_VISIBLE(entity, visible).
    Visible: 0x37b2_7ed0_e86b_4b03, [Entity, Bool] -> [];
    // CAM_SET_GAMEPLAY_HEADING_AND_PITCH(world heading, pitch, blend, queue only). Both angles
    // are in radians. The handler stores a request for the gameplay camera. With the last cell
    // false it applies the request at once (`hle::cheats::script::own::player::look`).
    LookHeadingPitch: 0xe18b_6473_5188_6512, [Float, Float, Float, Bool] -> [];
    // SET_PED_DENSITY_MULTIPLIER_THIS_FRAME(factor): one float of this frame's ped density.
    // The title resets it to 1.0 each frame (`hle::cheats::script::own::traffic::density`).
    PedDensity: 0x20e1_0293_d13a_dd21, [Float] -> [];
    // SET_VEHICLE_DENSITY_MULTIPLIER_THIS_FRAME(factor): two floats of this frame's vehicle
    // density. The title resets them to 1.0 each frame.
    VehicleDensity: 0x03d8_4ecc_9f9c_8b14, [Float] -> [];
    // GET_GAME_TIMER(): the title's game time in milliseconds, a u32 that wraps. The handler
    // (0x3e85810) reads the cell 0xabbef40. The timer update (0x2226040) adds the frame step to
    // it and 1 to the frame counter (GET_FRAME_COUNT). The caller (0x2226580) skips that update
    // while the game is paused, so both counters stop. The script engine's clock uses it.
    GameTimer: 0x582c_0998_b098_1713, [] -> [Int];
    // IS_LOOK_INVERTED(): whether the look setting of the player inverts up and down
    // (`hle::cheats::script::own::input::inverted`).
    LookInverted: 0xed7f_fef2_8849_edac, [] -> [Bool];
    // The road network's vehicle nodes, read in the title's code (`hle::cheats::script::own::road`).
    // The n-th closest node to a position: (position, n, heading out, link count out, flags) ->
    // node id, -1 when no node is loaded there. n 0 is the closest; n from 1 counts from the closest.
    NthNode: 0x5808_8992_beeb_1557, [Vector, Int, Buffer(NODE_VALUE_BYTES), Buffer(NODE_VALUE_BYTES), Int] -> [Int];
    // The position of a node: (id, position out); zeros for an id whose region is not loaded.
    NodePosition: 0xdb21_1e04_7172_8d00, [Int, Buffer(NODE_POSITION_BYTES)] -> [];
}

/// Our native with `id`.
pub fn own(id: u64) -> Option<&'static Own> {
    OWN.iter().find(|o| o.id == id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::natives::{Cell, index, catalogue};

    /// Whether the catalogue's cell `c` can hold our kind `k`.
    fn holds(k: Kind, c: Cell) -> bool {
        match k {
            Int => matches!(c, Cell::Int),
            Float => matches!(c, Cell::Float),
            // The generator reads some bools as ints: both are a 32-bit cell.
            Bool => matches!(c, Cell::Bool | Cell::Int),
            Entity => matches!(c, Cell::Entity | Cell::Unsettled),
            Vector => matches!(c, Cell::Vector | Cell::Unsettled),
            Buffer(_) => matches!(c, Cell::Pointer | Cell::Output | Cell::Wide),
        }
    }

    fn fits(kinds: &[Kind], cells: Vec<Cell>, what: &str) {
        let mut at = 0;
        for &k in kinds {
            assert!(holds(k, cells[at]), "{what}: {k:?} at cell {at} is {:?}", cells[at]);
            if k.cells() == 2 { assert_eq!(cells[at + 1], Cell::Second, "{what}: cell {}", at + 1); }
            at += k.cells();
        }
        assert_eq!(at, cells.len(), "{what}: cells");
    }

    #[test]
    fn each_own_native_is_in_the_catalogue_with_the_same_cells() {
        for (i, o) in OWN.iter().enumerate() {
            assert_eq!(o.native as usize, i);
            let e = &catalogue()[index(o.id).unwrap_or_else(|| panic!("{:?} not in the catalogue", o.native))];
            fits(o.args, e.args().collect(), &format!("{:?} args", o.native));
            fits(o.ret, e.ret().collect(), &format!("{:?} ret", o.native));
        }
    }
}
