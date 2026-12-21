//! The display API of the game runtime (`XDisplay*`), served from `QueryApiImpl` only when an
//! engine says whether its window can show HDR ([`set_hdr_source`]; vkx does, larp does not, and
//! without a source the API stays refused as before).
//!
//! `XDisplayTryEnableHdrMode(preference, info)` answers Enabled (1) with the luminances the
//! title tone maps to, or Disabled (2). A preference for the refresh rate is always Disabled, as
//! in the shared port (gdk_misc.cpp impl_XDisplayTryEnableHdrMode, main.cpp query_display_hdr).
//! Interface ids and slot order come from the shared port's tables (gdk_types.h, XDisplayImpl).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::RwLock;

use crate::com::Guid;
use crate::xgame::FirstUse;
use crate::xgameruntime::{new_object, table, Table, E_NOTIMPL};

/// The display API id.
pub const PROVIDER: Guid = Guid::new(
    0x03f0_fe74,
    0xfdd9,
    0x4e5c,
    [0xb6, 0x30, 0xf9, 0x33, 0x9c, 0x47, 0xac, 0xc5],
);
/// The interface this title asks for.
pub const IID: Guid = Guid::new(
    0x35f0_7670,
    0x706e,
    0x4bfb,
    [0x94, 0x76, 0x09, 0x07, 0x98, 0xc5, 0xeb, 0xf3],
);

/// What the window's screen can show, in nits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hdr {
    pub min_nits: f32,
    pub max_nits: f32,
    pub max_full_frame_nits: f32,
}

/// The engine's answer: `Some` when the window can show HDR10 now.
pub type HdrSource = fn() -> Option<Hdr>;

static SOURCE: RwLock<Option<HdrSource>> = RwLock::new(None);

/// Serves the display API with `source` (`None`: refused again).
pub fn set_hdr_source(source: Option<HdrSource>) {
    *SOURCE.write().unwrap_or_else(|e| e.into_inner()) = source;
}

fn source() -> Option<HdrSource> {
    *SOURCE.read().unwrap_or_else(|e| e.into_inner())
}

/// Whether the engine's window shows HDR10 now (false without an engine that says).
pub fn hdr_now() -> bool {
    source().and_then(|f| f()).is_some()
}

static USED: FirstUse = FirstUse::new();

const ENABLED: u32 = 1;
const DISABLED: u32 = 2;
const PREFER_REFRESH_RATE: u32 = 1;

/// `XDisplayHdrModeInfo`.
#[repr(C)]
pub struct Info {
    pub min_tone_map_luminance: f32,
    pub max_tone_map_luminance: f32,
    pub max_full_frame_tone_map_luminance: f32,
}

type This = *mut c_void;

extern "win64" fn unknown3(_: This) -> i32 {
    USED.note(3, "XDisplay slot 3 (unimplemented)");
    E_NOTIMPL
}

/// `XDisplayTryEnableHdrMode(preference, info)`.
extern "win64" fn try_enable_hdr_mode(_: This, preference: u32, info: *mut Info) -> u32 {
    USED.note(4, "XDisplayTryEnableHdrMode");
    let hdr = (preference != PREFER_REFRESH_RATE)
        .then(source)
        .flatten()
        .and_then(|f| f());
    eprintln!(
        "nativ64: XDisplayTryEnableHdrMode(preference {preference}): {}",
        match hdr {
            Some(h) => format!(
                "enabled, tone map {:.4}..{:.0} nits ({:.0} full frame)",
                h.min_nits, h.max_nits, h.max_full_frame_nits
            ),
            None => "disabled".into(),
        }
    );
    let h = hdr.unwrap_or(Hdr {
        min_nits: 0.0,
        max_nits: 0.0,
        max_full_frame_nits: 0.0,
    });
    if !info.is_null() {
        // SAFETY: the title's structure, 12 bytes.
        unsafe {
            *info = Info {
                min_tone_map_luminance: h.min_nits,
                max_tone_map_luminance: h.max_nits,
                max_full_frame_tone_map_luminance: h.max_full_frame_nits,
            };
        }
    }
    if hdr.is_some() {
        ENABLED
    } else {
        DISABLED
    }
}

extern "win64" fn unknown5(_: This) -> i32 {
    USED.note(5, "XDisplay slot 5 (unimplemented)");
    E_NOTIMPL
}

const SLOTS: usize = 6;
static VTBL: Table<SLOTS> = table!(SLOTS;
    unknown3,            // 3
    try_enable_hdr_mode, // 4
    unknown5,            // 5
);
static IIDS: [Guid; 1] = [IID];

/// The display object for `QueryApiImpl`, while an engine answers for the window.
pub fn query(api: &Guid, iid: &Guid) -> Option<*mut c_void> {
    (*api == PROVIDER && *iid == IID && source().is_some()).then(|| new_object(&VTBL, &IIDS))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xgameruntime::{method, QueryApiImpl};

    type Try = extern "win64" fn(This, u32, *mut Info) -> u32;

    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn query_api() -> *mut c_void {
        let mut out = std::ptr::null_mut();
        // SAFETY: valid ids and out pointer.
        unsafe { QueryApiImpl(&PROVIDER, &IID, &mut out) };
        out
    }

    #[test]
    fn refused_without_an_engine_then_answers_its_hdr() {
        let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_hdr_source(None);
        assert!(query_api().is_null(), "larp: refused as before");

        set_hdr_source(Some(|| {
            Some(Hdr {
                min_nits: 0.0001,
                max_nits: 1000.0,
                max_full_frame_nits: 500.0,
            })
        }));
        let obj = query_api();
        assert!(!obj.is_null());
        // SAFETY: slot 4's signature.
        let f: Try = unsafe { method(obj, 4) };
        let mut info = Info {
            min_tone_map_luminance: -1.0,
            max_tone_map_luminance: -1.0,
            max_full_frame_tone_map_luminance: -1.0,
        };
        assert_eq!(f(obj, 0, &mut info), ENABLED);
        assert_eq!(
            (
                info.min_tone_map_luminance,
                info.max_tone_map_luminance,
                info.max_full_frame_tone_map_luminance
            ),
            (0.0001, 1000.0, 500.0)
        );
        assert_eq!(f(obj, PREFER_REFRESH_RATE, std::ptr::null_mut()), DISABLED);

        set_hdr_source(Some(|| None));
        assert_eq!(f(obj, 0, &mut info), DISABLED, "SDR screen or HDR off");
        assert_eq!(info.max_tone_map_luminance, 0.0);
        set_hdr_source(None);
    }
}
