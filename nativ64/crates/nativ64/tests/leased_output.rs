//! CPU-only check of the real output lease and event-pump locking.
use nativ64::windowing::{self, Msg, RawSurface, WindowBackend};
use std::{ptr, sync::mpsc, thread, time::Duration};

struct Window(i32);
impl WindowBackend for Window {
    fn on_create(&mut self, _: usize, _: i32, _: i32, _: &str) {}
    fn on_show(&mut self, _: usize, _: bool) {}
    fn on_destroy(&mut self, _: usize) {}
    fn poll_events(&mut self) -> Vec<Msg> {
        vec![]
    }
    fn client_size(&self, _: usize) -> Option<(i32, i32)> {
        Some((self.0, 64))
    }
    fn content_surface(&mut self, _: usize) -> Option<RawSurface> {
        // No Vulkan function receives these handles.
        Some(RawSurface::Wayland {
            display: ptr::null_mut(),
            surface: ptr::null_mut(),
        })
    }
}
#[test]
fn a_held_surface_allows_window_events_and_delays_replacement() {
    windowing::set_backend(Box::new(Window(96)));
    let (entered, in_use) = mpsc::sync_channel(0);
    let (finish, release) = mpsc::channel();
    let (sizes, observed) = mpsc::channel();
    let (starting, attempt) = mpsc::sync_channel(0);
    let (done, replaced) = mpsc::channel();
    thread::scope(|s| {
        s.spawn(move || {
            windowing::with_content_output(1, None, |_, w, h| {
                assert_eq!((w, h), (96, 64));
                entered.send(()).unwrap();
                release.recv_timeout(Duration::from_secs(5)).unwrap();
            })
            .unwrap();
        });
        in_use.recv().unwrap();
        s.spawn(move || sizes.send(windowing::window_client_size(1)).unwrap());
        assert_eq!(
            observed.recv_timeout(Duration::from_secs(2)).unwrap(),
            Some((96, 64))
        );
        s.spawn(move || {
            starting.send(()).unwrap();
            windowing::set_backend(Box::new(Window(144)));
            done.send(()).unwrap();
        });
        attempt.recv().unwrap();
        assert!(matches!(
            replaced.recv_timeout(Duration::from_millis(50)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ));
        finish.send(()).unwrap();
        replaced.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(windowing::window_client_size(1), Some((144, 64)));
    });
}
