//! The input of a script: `input_grab`, `input_read`, `input_down` and `input_pressed`.
//!
//! The grab is `nativ64::gameinput::grab`. While a script holds it, the title reads a pad at
//! rest. The script tick renews the grab and takes the input of the tick ([`frame`]), so that
//! every script thread of one tick reads the same input. The undo entry of the grab gives the
//! input back at every end of the script. The lease of the grab gives it back when the ticks
//! stop.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use nativ64::gameinput::grab;
use nativ64_script::{Call, Undo, Value as LuaValue};

use super::{Answer, Cx, boolean};
use crate::tables::cheats::script::{Native, OWN};

/// Set while a script holds the grab.
static WANTED: AtomicBool = AtomicBool::new(false);
/// The input of the current tick.
static TICK: Mutex<Option<grab::Tick>> = Mutex::new(None);

fn tick() -> std::sync::MutexGuard<'static, Option<grab::Tick>> {
    TICK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Once per script tick, before the script threads run: renews the grab and takes the input
/// of the tick. Without a grab it does nothing.
pub(in crate::hle::cheats::script) fn frame() {
    if WANTED.load(Ordering::Acquire) {
        grab::renew();
        *tick() = Some(grab::take_tick());
    }
}

/// `input_grab(on)`: takes the input from the title or gives it back.
pub(super) fn grab_input(_: &Cx, args: &[LuaValue], undo: &mut Vec<Undo>) -> Answer {
    let [LuaValue::Bool(on)] = args else {
        return Err("it takes true or false".into());
    };
    WANTED.store(*on, Ordering::Release);
    grab::grab(*on);
    if *on {
        undo.push(Undo::call("input grab", Call::new("input_grab", vec![LuaValue::Bool(false)])).key("input grab"));
    } else {
        *tick() = None;
    }
    Ok(Vec::new())
}

/// `input_read()`: the pad's sticks (left x, y, right x, y), its triggers (left, right), the
/// mouse motion in device units since the last call (x, y) and the wheel notches. All 0
/// without a grab.
pub(super) fn read(_: &Cx, _: &[LuaValue], _: &mut Vec<Undo>) -> Answer {
    let t = tick().clone().unwrap_or_default();
    let (mx, my, wheel) = if WANTED.load(Ordering::Acquire) { grab::take_mouse() } else { (0.0, 0.0, 0) };
    let f = |v: f32| LuaValue::Float(f64::from(v));
    Ok(vec![
        f(t.left.0), f(t.left.1), f(t.right.0), f(t.right.1), f(t.triggers.0), f(t.triggers.1),
        LuaValue::Float(mx), LuaValue::Float(my), LuaValue::Int(i64::from(wheel)),
    ])
}

/// The look setting of the title: one i32 in the settings of the player. 0: normal, 1: up and
/// down inverted, 2: left and right inverted, 3: both.
mod look {
    /// The call of the setting's reader in the handler of `Native::LookInverted`. The catalogue
    /// checks the bytes of the handler.
    const CALL_AT: usize = 0x1e;
    /// The reader: it loads the settings manager, gets the settings with a virtual call and
    /// compares the setting. `None` is a byte of the manager's relative address.
    #[rustfmt::skip]
    const READER: [Option<u8>; 30] = {
        const fn b(v: u8) -> Option<u8> { Some(v) }
        [
            b(0x48), b(0x83), b(0xec), b(0x28),                         // sub rsp, 0x28
            b(0x48), b(0x8b), b(0x05), None, None, None, None,          // mov rax, [rip + manager]
            b(0x48), b(0x8b), b(0x48), b(0x08),                         // mov rcx, [rax + 8]
            b(0x48), b(0x8b), b(0x01),                                  // mov rax, [rcx]
            b(0xff), b(0x50), b(0x48),                                  // call [rax + 0x48]
            b(0x8b), b(0x80), b(0x08), b(0x02), b(0x00), b(0x00),       // mov eax, [rax + 0x208]
            b(0x83), b(0xe0), b(0xfd),                                  // and eax, !2
        ]
    };
    /// The end of the load of the manager in [`READER`]. Its relative address ends here.
    const MANAGER_END: usize = 11;
    const OWNER_AT: usize = 0x08;
    const SETTINGS_FN_AT: usize = 0x48;
    const LOOK_AT: usize = 0x208;
    const LEFT_RIGHT: u32 = 2;

    /// The address that the 4 bytes before `end` give, relative to `end`.
    unsafe fn relative(end: usize) -> usize {
        end.wrapping_add_signed(unsafe { (end as *const i32).sub(1).read_unaligned() } as isize)
    }

    /// Whether the setting inverts left and right. `None` when the code is not the known one or
    /// the settings do not exist yet.
    ///
    /// # Safety
    /// `handler` is the proven handler of `Native::LookInverted`, on the title's script thread.
    pub(super) unsafe fn left_right(handler: usize) -> Option<bool> {
        // SAFETY: the proven handler has these bytes. The reader is checked before its data.
        unsafe {
            if ((handler + CALL_AT) as *const u8).read() != 0xe8 {
                return None;
            }
            let reader = relative(handler + CALL_AT + 5);
            let known = |(i, b): (usize, &Option<u8>)| b.is_none_or(|b| ((reader + i) as *const u8).read() == b);
            if !READER.iter().enumerate().all(known) {
                return None;
            }
            let load = |at: usize| Some((at as *const usize).read()).filter(|&p| p != 0);
            let manager = load(relative(reader + MANAGER_END))?;
            let owner = load(manager + OWNER_AT)?;
            let settings: extern "win64" fn(usize) -> usize =
                std::mem::transmute(load(load(owner)? + SETTINGS_FN_AT)?);
            let settings = Some(settings(owner)).filter(|&p| p != 0)?;
            Some(((settings + LOOK_AT) as *const u32).read() & LEFT_RIGHT != 0)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        extern "win64" fn same(owner: usize) -> usize {
            // The settings follow the owner's pointer to its functions.
            owner
        }

        #[test]
        fn left_right_is_the_second_bit_and_unknown_code_gives_none() {
            let mut functions = [0usize; SETTINGS_FN_AT / 8 + 1];
            functions[SETTINGS_FN_AT / 8] = same as *const () as usize;
            let mut owner = [0u64; LOOK_AT / 8 + 1];
            owner[0] = functions.as_ptr() as u64;
            // The code, then the manager's pointer at 72 and the manager at 80.
            #[repr(align(8))]
            struct Image([u8; 96]);
            let mut image = Image([0; 96]);
            let at = image.0.as_ptr() as usize;
            let code = CALL_AT + 5;
            image.0[CALL_AT] = 0xe8; // the reader follows the call: relative 0
            for (i, b) in READER.iter().enumerate() {
                image.0[code + i] = b.unwrap_or(0);
            }
            let rel = (72 - (code + MANAGER_END)) as i32;
            image.0[code + MANAGER_END - 4..code + MANAGER_END].copy_from_slice(&rel.to_le_bytes());
            image.0[72..80].copy_from_slice(&(at + 80).to_le_bytes());
            for (value, want) in [(0u64, false), (1, false), (2, true), (3, true)] {
                owner[LOOK_AT / 8] = value;
                image.0[88..96].copy_from_slice(&(owner.as_ptr() as usize).to_le_bytes());
                // SAFETY: the bytes above.
                assert_eq!(unsafe { left_right(at) }, Some(want), "{value}");
            }
            image.0[code] = 0x90;
            std::hint::black_box(&image);
            // SAFETY: the check stops before the data.
            assert_eq!(unsafe { left_right(at) }, None);
        }
    }
}

/// `input_inverted()`: whether the player's look is inverted, as in the title: the right stick
/// left and right, up and down, then the mouse left and right, up and down.
pub(super) fn inverted(cx: &Cx, _: &[LuaValue], _: &mut Vec<Undo>) -> Answer {
    let own = &OWN[Native::LookInverted as usize];
    let y = cx.native(Native::LookInverted, vec![])?.first().is_some_and(boolean);
    let handler = cx.natives.address(own.id).map_err(|r| r.to_string())?;
    // SAFETY: the script tick on the title's script thread, the handler that just ran.
    let x = unsafe { look::left_right(handler) }.unwrap_or(false);
    let (mouse_x, mouse_y) = grab::mouse_inverted((x, y));
    Ok([x, y, mouse_x, mouse_y].map(LuaValue::Bool).to_vec())
}

/// The control that a script names, or why the name is not one.
fn control(args: &[LuaValue]) -> Result<grab::Control, String> {
    let [LuaValue::Str(name)] = args else {
        return Err("it takes the name of a key or of a pad button".into());
    };
    grab::control(name).ok_or_else(|| {
        format!("{name:?} is not a key name (W, SPACE, LCTRL, MOUSE1) or a pad button ({}A, {}LeftShoulder)",
                grab::PAD_PREFIX, grab::PAD_PREFIX)
    })
}

/// `input_down(name)`: whether the key or pad button is held in this tick.
pub(super) fn down(_: &Cx, args: &[LuaValue], _: &mut Vec<Undo>) -> Answer {
    let c = control(args)?;
    Ok(vec![LuaValue::Bool(tick().as_ref().is_some_and(|t| t.down(&c)))])
}

/// `input_pressed(name)`: whether the key or pad button was pressed since the last tick.
pub(super) fn pressed(_: &Cx, args: &[LuaValue], _: &mut Vec<Undo>) -> Answer {
    let c = control(args)?;
    Ok(vec![LuaValue::Bool(tick().as_ref().is_some_and(|t| t.pressed(&c)))])
}

/// `input_device()`: the device that the player used last, "pad" or "keys", or nil before any
/// use. It does not need a grab.
pub(super) fn device(_: &Cx, _: &[LuaValue], _: &mut Vec<Undo>) -> Answer {
    Ok(vec![match grab::last_device() {
        Some(grab::Device::Pad) => LuaValue::Str("pad".into()),
        Some(grab::Device::Keys) => LuaValue::Str("keys".into()),
        None => LuaValue::Nil,
    }])
}
