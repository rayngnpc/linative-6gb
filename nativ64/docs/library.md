# nativ64: the host API library

`crates/nativ64` reimplements, natively on Linux x86_64, the Windows host APIs the title's
binaries import (kernel32, `api-ms-win-core-*`, `api-ms-win-crt-*`, ...). The host library does not depend
on the renderer. The runner links it alongside larp.

## Layout

- One Rust module per Windows module, named like `tools/import_map.py` normalizes it
  (lowercase, no `.dll`, API-set version suffix dropped, `-` becomes `_`):
  `api-ms-win-core-synch` -> `src/api_ms_win_core_synch.rs`.
- `src/handles.rs` (not a Windows module): the process-wide handle table and the kernel objects
  in it (events, mutexes, semaphores), the wait engine and the named-object namespace; the
  exports that use it are declared in `api_ms_win_core_synch.rs` and `api_ms_win_core_handle.rs`.
- `src/registry.rs`: `Export { module, name, addr, status }`, `Status::{Native, Stub}`,
  `lookup(module, name)`, `normalize_module`, and the C function `nativ64_lookup`.
- `src/lib.rs`: `TABLES` lists each module's `EXPORTS`; `exports()` iterates them all.
- `src/bin/nativ64-status.rs`: prints the status file for the import map
  (see "Library view" in `import-map.md`).

## Adding a function

Declare it in the module file with the `win32!` macro; the declaration is also the
registration. The macro registers each function under the API-set name and under its
`kernel32` forwarder.

```rust
win32! {
    module "api-ms-win-core-synch" => "kernel32";
    Native fn Sleep(milliseconds: u32) { /* ... */ }
}
```

Use `Stub` for a function that exists but does nothing useful yet. For a new module, create
the file and add its `EXPORTS` to `TABLES`. Write a unit test that calls through the win64
function. Then check the new tab of the map.

## COM objects (`src/com.rs`)

GameInput and the game runtime use the host COM toolkit. Larp supplies the D3D12 interfaces. `Guid` is the Windows layout; `ComObject<V, T>` is `#[repr(C)]`: vtable pointer first,
then an atomic reference count, the IIDs it answers to and the payload `T`
(`ComObject::create(&VTBL, &IIDS, data)` returns a raw pointer with count 1). `IUnknownVtbl<V, T>`
provides `QueryInterface` (IUnknown and the listed IIDs; `E_NOINTERFACE`, `E_POINTER` for NULL
`out` or IID, `out` always cleared), `AddRef`, and `Release` (frees the object at zero).
To declare an interface: a `#[repr(C)]` vtable struct whose first field is `IUnknownVtbl<V, T>`
(initialised with `IUnknownVtbl::new()`), then one `unsafe extern "win64" fn(*mut ComObject<V, T>, ..)`
per method in published order; fill a `static`. Tests call through the vtable
(`gameinput.rs` is the model). Interfaces that inherit another's methods repeat them first in
their own vtable struct.

The game runtime (`xgameruntime.rs`) serves its APIs from `QueryApiImpl(api, iid)`: the system
API, the user provider (`xuser.rs`: one offline local user "Player", signed in, every privilege)
and the task queue / async provider (`xasync.rs`: queues with manual, thread-pool, serialized and
immediate ports, async blocks completed through the block's queue; the minimum the user path
needs). Their objects are `Table<N>`s of untyped slots built with `table!`; a slot with no method
is `slot_trap::<AREA, SLOT>`, which logs the area and slot (and the function's name, when the
slot order gives it) once and answers `E_NOTIMPL`. The task queue provider also runs `XAsyncRun`
(the title's work on the block's work port, completing with its HRESULT) and queue monitors. Every
other API is refused and logged.

`GameInput.dll` is imported by ordinal: `src/gameinput.rs` has an `ORDINALS` table like
`ws2_32`, wired in `lookup_ordinal`. It exposes an `IGameInput` with one virtual gamepad (always
connected; device callbacks enumerate it, readings answer `GetGamepadState`). Buttons come from
`NATIV64_INPUT_SCRIPT` (`<mask hex>@<seconds>[+<duration>]`, comma separated, seconds from the
first reading query, default hold 0.3 s: `4@25,4@35` presses A twice) and from
`gameinput::set_keyboard_buttons`, which the Wayland window backend calls from its keyboard
events (OR-ed with the script). Keys are raw evdev codes, i.e. physical positions of a QWERTY
layout (the keymap is ignored); key repeat is ignored and focus loss releases everything.
Enter / Space = A; Escape / Backspace = B; X = X; Y = Y; arrows = dpad; Tab = View; M = Menu;
Q / E = left / right shoulder (0x400 / 0x800). A connected Xbox-compatible `/dev/input/js0`
adds its buttons, both sticks and triggers to the same reading. The host uses the kernel's axis
and button maps and retries if the pad disconnects.

The keyboard and mouse also drive the sticks and triggers, for a machine whose js0 is silent
(Steam's virtual pad while Steam turns the real controller into keys and mouse). W / A / S / D
are the left stick at full deflection, diagonals on the unit circle. Left Shift is the left
stick click, C the right stick click, F the left trigger, R the right trigger. A left click in
the window captures the mouse: the compositor locks the pointer, mouse motion becomes the right
stick, the left button is the right trigger, the right button the left trigger and the middle
button the right stick click. The click that captures presses nothing. F11 releases the mouse,
and so does focus loss. Uncaptured, the mouse does nothing to the title. The right stick follows
mouse speed: 1000 unaccelerated units per second is full deflection, times
`NATIV64_MOUSE_SENSITIVITY` (default 1), and the stick falls back to zero with a 60 ms time
constant once the mouse stops, measured on the clock, so a given mouse movement turns the camera
by the same amount at any frame rate. The window backend hands these values to
`gameinput::set_keyboard_axes` and `gameinput::add_mouse_motion`; each axis is the sum of js0
and keyboard/mouse, clamped to its range. Mouse capture needs the compositor's
`zwp_relative_pointer_manager_v1` and `zwp_pointer_constraints_v1`; without them the log says so
and only the keys work. `NATIV64_KBM=0` turns all of this off and keeps the button keys above.

Wayland and X11 hide the desktop cursor over the game window, even before the first click or
when F11 releases the mouse. Wayland keeps an arrow in clickable title menus. The map draws
its own reticle. Set `NATIV64_CURSOR=show` to restore the previous cursor behavior.

`NATIV64_PAD=off` leaves js0 unread, for a controller that reports a stick pushed while nobody
touches it. The log names a pad that connects with a stick more than half its throw from the
centre.
The log shows `nativ64: gamepad keyboard/mouse axes in use` the first time a reading carries such
a value, and `nativ64: gamepad mouse look on` / `off (<reason>)` at each capture and release.

Switches from the larp fork's input, all off by default (`src/gameinput/bindings.rs`):
`NATIV64_CONTROLS=pc` swaps the key map above for larp's PC map (Shift A, Space X, R and
Backspace B, F Y, E d-pad right, Tab LB, Q RB, Ctrl L3, C R3, V View, Escape / P / M Menu,
arrows and 1 to 4 the d-pad, W/A/S/D the left stick, I/J/K/L the right stick, Z / X the
triggers); with the mouse captured, the side buttons are LB and RB and each wheel notch taps the
d-pad, left away from the player and right toward (70 ms pressed, 70 ms released, in order).
`NATIV64_CONTROLS_INI=<file>` rebinds it in larp's `controls.ini` format (and turns it on).
`NATIV64_MOUSE_DEADZONE=0.24` lifts the mouse stick over a deadzone of that radius,
`lift + (1 - lift) * min(len, 1)` with the direction kept, and drops it to zero 40 ms after the
last motion. `NATIV64_MOUSE_INVERT_Y=1` and `NATIV64_WHEEL_INVERT=1` turn the mouse's y and the
wheel around.
`NATIV64_RUMBLE=1` (off by default, and never with `NATIV64_PAD=off`) sends the title's
`SetRumbleState` motor levels to the pad as kernel force feedback: one `FF_RUMBLE` effect on
the event node of js0, set from a thread of ours (`src/gameinput/rumble.rs`). A pad without
force feedback or a node that cannot be opened for writing is one log line.

On either engine, `NATIV64_DS_TRIGGERS=1` enables game-controlled DualSense triggers.
`NATIV64_DS_LIGHTBAR=title` follows the game's colours and resets to dim blue on normal
exit. Use `NATIV64_DS_LIGHTBAR=RRGGBB` for a fixed colour instead. Neither option is on by
default. The input hook checks the mapped build, source file and original handler before
reading effects. `NATIV64_PAD_EFFECTS_LOG=1` logs trigger changes. Only the selected, writable
DualSense advertises trigger motors. Each released trigger falls back to its own
`SetRumbleState` level. The writer sends effects through `/dev/hidraw*` without setting
the motor flags. Reading callbacks are stored and never fire.

### Direct mouse and keyboard prompts

Set `LARP_MNK=1` to request direct camera input at startup, or save `darner_mouse = on`
in `larp-settings.ini`. `LARP_MNK=0` overrides the file and keeps mouse-to-stick input. A refused camera
hook leaves the ordinary controls in place. `NATIV64_KBM=0` prevents activation.

Click to capture the pointer. Motion adds to stick look in play and selects a segment
while the weapon wheel is open. F11 releases the pointer. Neither the camera nor the
wheel takes motion while input is gated.

The same request installs the menu and map hooks (`src/hooks/menuhook.rs`,
`src/hooks/mapmouse.rs`), and only after the camera hook succeeds. In a menu the pointer is
free: a click selects the item under it, and the wheel moves through a list one row per
notch. The hook checks that the item is still live before it confirms a click. On the pause
map the drag pans and the wheel zooms around the pointer. Positions go through the window's
fit and then the 16:9 stage. On wide output a press in a side band is not a click, even if
the pointer moves into the stage before the title reads it.

An explicit PC map or `NATIV64_CONTROLS_INI` keeps its bindings. Otherwise the direct
camera uses the Darner map. `LARP_MNK_BINDINGS` names a replacement Darner file.
Its built-in map uses `Sprint = Shift` and `SprintMode = TapA`. Hold Shift while moving
on foot. `Click` clicks the left stick once, `HoldLs` holds it, `TapA` taps A repeatedly,
and `HoldA` holds A. Without `SprintMode`, a custom sprint key still presses A.
For a ground driver, forward and back become gas and brake. Left and right steer, and
the interact key sounds the horn. These rules do not apply to a passenger or pilot.

Set `LARP_PROMPTS=keys` to request key labels for supported static pad icons, or
`LARP_PROMPTS=playstation` for PlayStation symbols. Both engines support both styles. If the icon
movie cannot be redrawn, the game keeps its original icons. A label names a button, not its current action. Animated prompts stay stock. Reconnecting a pad does not change
the labels. Restart to change maps or prompt style.

## Native wide output

`LARP_RESOLUTION` overrides `resolution` in `larp-settings.ini`. Only `3440x1440`,
`5120x1440` and `2560x1080` select the native wide profile. It reports one 60 Hz SDR
mode to guest DXGI. The presenter uses that size even with a 3840x2160 UI plane.
A mismatched image or display patch stops startup before the device opens.

For native wide output, radar placement defaults to `centered` and scale to `100%`. The
scene fills the screen and the HUD is drawn in a centered 16:9 area. In that mode larp does
no HUD tracking at all. `LARP_HUD_PLACEMENT='screen edges'` is experimental: larp then
tracks which overlay writes carry a corrected picture, fixed for the whole run at startup.
After an indirect write or a mixed overlay update it can stretch a piece of the HUD for a
frame. These settings do not change the window or the camera FOV.

## Windowing (`src/windowing.rs`)

`ext-ms-win-rtcore-ntuser-{window,window-ansi,message,message-ansi}` (also exported under
`user32`) share `windowing.rs`: class registry (atoms from `0xC000`, case-insensitive names,
`ERROR_CLASS_ALREADY_EXISTS` / `ERROR_INVALID_PARAMETER`), window table (HWNDs from `0x10000`,
distinct from kernel handles) and one message queue per thread. `CreateWindowExA` calls the
class procedure synchronously: `WM_NCCREATE` (FALSE aborts, NULL), `WM_CREATE` (-1 aborts), then
`WM_SIZE`, `WM_MOVE`, and `ShowWindow` for `WS_VISIBLE`. `ShowWindow` sends `WM_SHOWWINDOW`,
`WM_SIZE`, `WM_ACTIVATE`. `PeekMessageA` never blocks (hwnd / range filters, `PM_REMOVE`).
`DefWindowProcA`: `WM_NCCREATE` -> TRUE, `WM_CLOSE` -> destroy (`WM_DESTROY`, `WM_NCDESTROY`).
Skipped: `WM_GETMINMAXINFO`, `WM_NCCALCSIZE`, `WM_WINDOWPOSCHANGING/CHANGED`, non-client area,
focus chains, paint/timer, sent messages, `W` variants, `WM_CHAR` from `TranslateMessage`.
The host seam is the `WindowBackend` trait (`on_create`, `on_show`, `on_destroy`,
`poll_events`); only `HeadlessBackend` exists, the Wayland/X11 Vulkan surface comes later.

## File paths (rule for the file APIs)

`\` maps to `/`; a drive prefix (`G:`) is dropped. Reads search a list of directories: the package
root (the exe's directory) first, then the extra directories set with
`nativ64::paths::set_extra_package_dirs` (`nativ64-run --data DIR`, repeatable), then those of the
environment variable `NATIV64_PACKAGE_DIRS` (colon-separated, empty entries ignored). The first
directory where the path exists wins (each component is matched ignoring case when the exact name
is missing); when none has it, the package-root mapping is returned. A path starting with `/` as
written is a host path. The package directories are never written: writes go to
`$XDG_DATA_HOME/nativ64/<exe stem>` (default `~/.local/share`). `nativ64::paths` implements the
read side (`map_read_path`, `package_dirs`), plus `package_root` and `write_dir`.

Guest DLLs the base mapped are registered with `nativ64::process::register_module` (name, base,
export lookup): `GetModuleHandle*` returns their real base and `GetProcAddress` resolves their
exports.

## ABI rules

- Every export is `unsafe extern "win64"`: the Windows x64 convention, whatever the host's.
- Use Windows sizes: `DWORD` = `u32`, `BOOL` = `i32`, `LONG` = `i32` (never `i64`; Linux
  `long` is 64-bit), `LONGLONG` = `i64`, `HANDLE` = pointer-sized.
- Strings are UTF-16 (`u16`) for `W` functions; `A` functions take the ANSI code page.
- Failures return the documented value and set the error with `set_last_error` (read back by
  `GetLastError`, thread-local), e.g. `ERROR_NOACCESS` (998) for a bad pointer.
- Never unwind across the boundary: no panics in exports.

## Base adapters

A base plugs in through a thin adapter. It must:

1. For each import `module!function` (or ordinal) of the loaded binaries, call
   `nativ64_lookup(module, name)` (C) or `nativ64::lookup` (Rust). Module names may be given
   as in the import table; the library normalizes them.
2. Patch the returned address into the import thunk. NULL means "not implemented here":
   the base falls back to its own implementation or traps.
3. Call the functions with the win64 convention (on Linux, the base's thunk or JIT must
   handle the switch from System V).
4. Own what the library does not: loading PE images, TLS setup, and anything outside the
   Windows host APIs (Direct3D, GPU).

### Main module

A base that loads the main image tells the library where it is, once, after mapping and before
running the entry point: Rust `nativ64::process::set_main_module(base, path)` (`path` is UTF-8,
the file's path as the base knows it). `GetModuleHandle(NULL)`, `GetModuleFileName(NULL, ...)`
and `GetModuleHandle(<exe name>)` read it. Without it they fail with `ERROR_MOD_NOT_FOUND`.
The library gives host modules (kernel32, `api-ms-win-*`, ...) synthetic handles for
`LoadLibraryEx`/`GetProcAddress`; other DLLs are not found.
