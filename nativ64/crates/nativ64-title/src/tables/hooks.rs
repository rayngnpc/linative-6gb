//! The hook table entries vkx runs place, from larp-native's `larp-game` `hooks.rs` and `mips.rs`
//! (GPL-3.0-or-later): the types, and the one function the cheats' session boundary detours.

/// A title function a detour replaces the start of.
#[derive(Debug, Clone, Copy)]
pub struct Function {
    /// Its offset in the image.
    pub rva: usize,
    /// Its first whole instructions, five bytes or more: what the detour's
    /// jump displaces. None is a relative branch or a branch's target.
    pub entry: &'static [u8],
    /// Offsets in `entry` of the 32-bit displacements of RIP-relative
    /// operands.
    pub rip_relative: &'static [usize],
}

/// A load in title code rewritten in place: its offset, its bytes as the build has them, and
/// the bytes written over them.
#[derive(Debug, Clone, Copy)]
pub struct Load {
    pub rva: usize,
    pub old: &'static [u8],
    pub new: &'static [u8],
}

/// A direct call in title code: where it is and its five bytes.
#[derive(Debug, Clone, Copy)]
pub struct CallSite {
    pub rva: usize,
    pub bytes: [u8; 5],
}

/// The hooks of one build that vkx runs use.
#[derive(Debug, Clone, Copy)]
pub struct Hooks {
    /// `frame_render_phases_create()`: builds every render phase once, at a session's start;
    /// detoured as the session boundary the cheats wait out.
    pub render_phases_create: Option<Function>,
}

const MASTER: Hooks = Hooks {
    render_phases_create: Some(Function { rva: 0x1D8_7EF0, entry: &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57], rip_relative: &[] }),
};

/// The hooks for the build whose BLAKE3 is `blake3_hex`, if we have them.
pub fn hooks(blake3_hex: &str) -> Option<&'static Hooks> {
    super::identify(blake3_hex).map(|_| &MASTER)
}
