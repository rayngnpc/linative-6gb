//! What the hook sets call under `larp_hle::` in larp, as far as vkx runs need it: the
//! single-player cheats ([`cheats`]) and the Cheats page they are picked on ([`settings`]).
//! Copies of larp-hle's files (GPL-3.0-or-later), larp's settings pages and renderer left out.

pub mod cheats;
pub mod natives;
pub mod settings;
