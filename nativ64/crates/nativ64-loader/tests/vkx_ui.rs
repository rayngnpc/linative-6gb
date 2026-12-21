//! The host's interface (`vkx_ui_*`, what VISE's overlay draws through) on this machine's card: a
//! headless device, a frame call that draws a window, a button, a HUD rectangle and a canvas
//! through vkx's draw table, then pictures presented through the title's present path, where the
//! interface is drawn. Uses the GPU, so it runs only when asked (best under the validation layer):
//! `NATIV64_VKX_GPU_TEST=1 VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation cargo test -p
//! nativ64-loader --features vkx --test vkx_ui -- --ignored --nocapture`.
#![cfg(feature = "vkx")]

use std::ffi::{c_char, c_int, c_void};
use std::sync::atomic::{AtomicU32, Ordering};

unsafe extern "C" {
    fn vkx_hud_test_present(frames: u32, width: u32, height: u32) -> i32;
}

static FRAMES: AtomicU32 = AtomicU32::new(0);
static CANVAS: AtomicU32 = AtomicU32::new(0);

/// The table's function at `index` (0 begin_window, after the size and the context).
fn f(index: usize) -> usize {
    nativ64_vkx::window::ui_bridge().unwrap()[2 + index] as usize
}

fn frame(width: u32, height: u32) {
    FRAMES.fetch_add(1, Ordering::Relaxed);
    let t = nativ64_vkx::window::ui_bridge().unwrap();
    let ctx = t[1] as *mut c_void;
    // SAFETY: the table's functions with vkx.h's prototypes, inside the frame call.
    unsafe {
        let begin: extern "C" fn(*mut c_void, *const c_char, f32, f32, f32, f32, u32) -> c_int =
            std::mem::transmute(f(0));
        let end: extern "C" fn(*mut c_void) = std::mem::transmute(f(1));
        let text: extern "C" fn(*mut c_void, *const c_char) = std::mem::transmute(f(2));
        let button: extern "C" fn(*mut c_void, *const c_char) -> c_int = std::mem::transmute(f(3));
        let rect: extern "C" fn(*mut c_void, f32, f32, f32, f32, f32, f32, f32, f32, f32) = std::mem::transmute(f(11));
        let create: extern "C" fn(*mut c_void, u32, u32) -> u32 = std::mem::transmute(f(20));
        let update: extern "C" fn(*mut c_void, u32, *const u8, usize, u32) -> c_int = std::mem::transmute(f(21));
        let draw: extern "C" fn(*mut c_void, u32, f32, f32, f32, f32, f32, f32, f32, f32) -> c_int =
            std::mem::transmute(f(22));
        if begin(ctx, c"GPU test".as_ptr(), 40.0, 40.0, 320.0, 160.0, 0) != 0 {
            text(ctx, c"Drawn by vkx".as_ptr());
            button(ctx, c"A button".as_ptr());
        }
        end(ctx);
        rect(ctx, width as f32 - 340.0, 20.0, 300.0, 40.0, 0.1, 0.5, 0.2, 0.8, 6.0);
        let mut canvas = CANVAS.load(Ordering::Relaxed);
        if canvas == 0 {
            canvas = create(ctx, 64, 64);
            CANVAS.store(canvas, Ordering::Relaxed);
        }
        // A new picture each frame, as a streaming canvas sends.
        let n = FRAMES.load(Ordering::Relaxed) as u8;
        let px: Vec<u8> = (0..64 * 64).flat_map(|i| [(i % 64) as u8 * 4, n.wrapping_mul(8), 128, 255]).collect();
        assert_eq!(update(ctx, canvas, px.as_ptr(), px.len(), 256), 1);
        assert_eq!(draw(ctx, canvas, 400.0, height as f32 / 2.0, 128.0, 128.0, 1.0, 1.0, 1.0, 1.0), 1);
    }
}

#[test]
#[ignore = "uses the GPU: NATIV64_VKX_GPU_TEST=1"]
fn the_interface_draws_on_presents() {
    if std::env::var_os("NATIV64_VKX_GPU_TEST").is_none() {
        eprintln!("skipped: set NATIV64_VKX_GPU_TEST=1");
        return;
    }
    nativ64_loader::vkx::select(&nativ64_vkx::memory::Config { title_budget: "stock".into(), trace_vm: false })
        .unwrap();
    let settings = nativ64_vkx::settings::from_env_at(|k| std::env::var(k).ok(), None);
    let (w, h) = (2560, 1440);
    nativ64_vkx::device::start(&nativ64_vkx::device::Config {
        window: nativ64_vkx::device::Window::Headless,
        title: "vkx ui test".into(),
        width: w,
        height: h,
        device_name: settings.device_name.clone(),
        hud: settings.hud,
        ..Default::default()
    })
    .unwrap();
    assert!(nativ64_vkx::window::ui_available(), "vkx 0.55");
    assert!(nativ64_vkx::window::set_ui_frame(frame));
    // SAFETY: a started device; the function makes and releases its own image.
    let presented = unsafe { vkx_hud_test_present(40, w, h) };
    assert_eq!(presented, 40, "every present with the interface drawn");
    assert!(FRAMES.load(Ordering::Relaxed) >= 40, "a frame per present");
    // Another size: the interface is laid out again (its fonts at another scale).
    // SAFETY: as above.
    assert_eq!(unsafe { vkx_hud_test_present(10, 3840, 2160) }, 10);
    nativ64_vkx::device::stop();
}
