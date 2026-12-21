use super::*;
use nativ64::windowing::{WA_ACTIVE, WM_ACTIVATE};
use std::time::{Duration, Instant};

#[test]
fn only_adjacent_motion_or_configure_of_one_window_can_replace() {
    let motion = |event| {
        Event::MotionNotify(MotionNotifyEvent {
            event,
            ..Default::default()
        })
    };
    let config = |window| {
        Event::ConfigureNotify(ConfigureNotifyEvent {
            window,
            ..Default::default()
        })
    };
    assert!(replaces(&motion(1), &motion(1)));
    assert!(!replaces(&motion(1), &motion(2)));
    assert!(replaces(&config(1), &config(1)));
    assert!(!replaces(&config(1), &config(2)));
    for edge in [
        Event::FocusOut(Default::default()),
        Event::ButtonRelease(Default::default()),
        Event::KeyRelease(Default::default()),
        Event::ClientMessage(ClientMessageEvent::new(32, 1, 2u32, [0u32; 5])),
    ] {
        assert!(!replaces(&edge, &edge));
        assert!(!replaces(&motion(1), &edge));
        assert!(!replaces(&edge, &config(1)));
    }
}

// The gate script runs each of these in a fresh process. Never probe an inherited desktop.
#[test]
#[ignore = "scripts/test-xcb.sh supplies an unloadable libxcb.so.1 before process startup"]
fn missing_library() {
    assert!(std::env::var_os("DISPLAY").is_none());
    let err = X11Backend::new().err().unwrap().to_string();
    assert!(err.contains("cannot load libxcb"), "{err}");
}

#[test]
#[ignore = "requires no DISPLAY and a functioning libxcb"]
fn missing_server() {
    assert!(std::env::var_os("DISPLAY").is_none());
    let err = X11Backend::new().err().unwrap().to_string();
    assert!(err.contains("cannot connect to DISPLAY"), "{err}");
}

#[track_caller]
fn until(mut ready: impl FnMut() -> bool) {
    let limit = Instant::now() + Duration::from_secs(3);
    while !ready() {
        assert!(Instant::now() < limit, "X event reader timed out");
        thread::sleep(Duration::from_millis(2));
    }
}
fn private_display() {
    let display = std::env::var("NATIV64_TEST_XVFB")
        .expect("start an authenticated Xvfb with scripts/test-xcb.sh");
    assert_eq!(std::env::var("DISPLAY").as_deref(), Ok(display.as_str()));
    assert!(std::env::var_os("WAYLAND_DISPLAY").is_none());
}

#[test]
#[ignore = "private Xvfb window cursor gate"]
fn window_cursor() -> Result<()> {
    use x11rb::protocol::xtest::ConnectionExt as _;
    private_display();
    let mut b = X11Backend::with_sink(|_| {})?;
    b.on_create(7, 640, 480, "Cursor fixture");
    b.call(|s| {
        let w = &s.wins[&7];
        let legacy = std::env::var("NATIV64_CURSOR").as_deref() == Ok("show");
        let expected = if legacy {
            x11rb::NONE
        } else {
            s.pointer.cursor
        };
        if !legacy {
            assert_ne!(
                expected,
                x11rb::NONE,
                "need a blank cursor even without XI2"
            );
        }
        for id in [w.parent, w.child] {
            assert!(s.conn.xtest_compare_cursor(id, expected)?.reply()?.same);
        }
        Ok(())
    })
}

#[test]
#[ignore = "private Xvfb protocol gate"]
fn protocol() -> Result<()> {
    private_display();
    let (posted, events) = mpsc::channel();
    let mut b = X11Backend::with_sink(move |m| posted.send(m).unwrap())?;
    // This second client is the protocol test's mock WM, not a backend connection.
    let (wm, screen) = XCBConnection::connect(None)?;
    let root = wm.setup().roots[screen].root;
    let a = Atoms::new(&wm)?.reply()?;
    let atoms = |id, prop| -> Result<Vec<u32>> {
        Ok(wm
            .get_property(false, id, prop, AtomEnum::ATOM, 0, 64)?
            .reply()?
            .value32()
            .unwrap()
            .collect())
    };
    let ids = |b: &X11Backend| b.call(|s| Ok((s.wins[&7].parent, s.wins[&7].child)));
    b.on_create(7, 640, 480, "XCB protocol fixture");
    let (parent, child) = ids(&b)?;
    assert_eq!(wm.query_tree(child)?.reply()?.parent, parent);
    assert_eq!(wm.query_tree(parent)?.reply()?.parent, root);
    assert!(!wm.get_window_attributes(parent)?.reply()?.override_redirect);
    assert_eq!(wm.get_geometry(child)?.reply()?.border_width, 0);
    assert_eq!(
        wm.get_property(false, parent, a._NET_WM_NAME, a.UTF8_STRING, 0, 64)?
            .reply()?
            .value,
        b"XCB protocol fixture"
    );
    assert_eq!(
        wm.get_property(false, parent, AtomEnum::WM_CLASS, AtomEnum::STRING, 0, 64)?
            .reply()?
            .value,
        b"nativ64\0nativ64\0"
    );
    assert_eq!(atoms(parent, a.WM_PROTOCOLS)?, [a.WM_DELETE_WINDOW]);
    assert_eq!(
        atoms(parent, a._NET_WM_STATE)?,
        [
            a._NET_WM_STATE_MAXIMIZED_HORZ,
            a._NET_WM_STATE_MAXIMIZED_VERT
        ]
    );
    b.on_show(7, true);
    assert_eq!(
        wm.get_window_attributes(child)?.reply()?.map_state,
        MapState::VIEWABLE
    );
    b.set_content_size(7, 16, 9);
    // No poll_events between the resize requests and observing the actual child.
    let geometry = || -> Result<_> {
        let g = wm.get_geometry(child)?.reply()?;
        Ok((g.x, g.y, g.width, g.height))
    };
    for (w, h, expected) in [
        (801, 601, (0, 75, 801, 450)),
        (999, 301, (232, 0, 535, 301)),
    ] {
        wm.configure_window(parent, &ConfigureWindowAux::new().width(w).height(h))?
            .check()?;
        until(|| geometry().unwrap() == expected);
        assert_eq!(b.client_size(7), Some((w as i32, h as i32)));
        assert_eq!(
            b.call(|s| {
                let d = &s.wins[&7].output.descriptor;
                Ok((
                    d.width.load(Ordering::Acquire),
                    d.height.load(Ordering::Acquire),
                ))
            })?,
            (u32::from(expected.2), u32::from(expected.3))
        );
    }
    b.poll_events();
    let sizes: Vec<_> = events.try_iter().collect();
    assert_eq!(
        sizes
            .iter()
            .filter(|m| m.message == WM_SIZE)
            .map(|m| m.lparam)
            .collect::<Vec<_>>(),
        [makelong(999, 301)]
    );
    b.set_content_size(7, 4, 3);
    assert_eq!(geometry()?, (299, 0, 401, 301));
    wm.set_input_focus(InputFocus::PARENT, parent, x11rb::CURRENT_TIME)?
        .check()?;
    // A grab or pointer-focus notification must not deactivate the title.
    for (mode, detail) in [
        (NotifyMode::GRAB, NotifyDetail::NONLINEAR),
        (NotifyMode::NORMAL, NotifyDetail::POINTER),
    ] {
        wm.send_event(
            false,
            parent,
            EventMask::FOCUS_CHANGE,
            FocusOutEvent {
                response_type: FOCUS_OUT_EVENT,
                event: parent,
                mode,
                detail,
                ..Default::default()
            },
        )?
        .check()?;
        wm.send_event(
            false,
            parent,
            EventMask::FOCUS_CHANGE,
            FocusInEvent {
                response_type: FOCUS_IN_EVENT,
                event: parent,
                mode,
                detail,
                ..Default::default()
            },
        )?
        .check()?;
    }
    wm.set_input_focus(InputFocus::PARENT, child, x11rb::CURRENT_TIME)?
        .check()?;
    wm.set_input_focus(InputFocus::PARENT, root, x11rb::CURRENT_TIME)?
        .check()?;
    for kind in [a.UTF8_STRING, a.WM_PROTOCOLS] {
        wm.send_event(
            false,
            parent,
            EventMask::NO_EVENT,
            ClientMessageEvent::new(32, parent, kind, [a.WM_DELETE_WINDOW, 0, 0, 0, 0]),
        )?
        .check()?;
    }
    // Critical edges are already posted, even when the guest does not peek.
    let mut edges = Vec::new();
    until(|| {
        edges.extend(events.try_iter());
        edges.iter().any(|m| m.message == WM_CLOSE)
    });
    assert_eq!(
        edges
            .iter()
            .map(|m| (m.message, m.wparam))
            .collect::<Vec<_>>(),
        [(WM_ACTIVATE, WA_ACTIVE), (WM_ACTIVATE, 0), (WM_CLOSE, 0)]
    );
    let output = b.pin_output(7).unwrap();
    let descriptor = output.descriptor();
    // The title connection owns this grab. Destroying a different HWND must not
    // ungrab it; unmapping the grab's ancestor must release it, even with live pins.
    let grab = |c: &XCBConnection, window| -> Result<_> {
        Ok(c.grab_pointer(
            false,
            window,
            EventMask::BUTTON_PRESS,
            GrabMode::ASYNC,
            GrabMode::ASYNC,
            0u32,
            0u32,
            x11rb::CURRENT_TIME,
        )?
        .reply()?
        .status)
    };
    assert_eq!(b.call(move |s| grab(&s.conn, child))?, GrabStatus::SUCCESS);
    b.on_create(8, 320, 200, "unrelated");
    b.on_destroy(8);
    assert!(output.attached());
    assert_eq!(b.pin_output(7).unwrap().descriptor(), descriptor);
    assert_eq!(grab(&wm, root)?, GrabStatus::ALREADY_GRABBED);
    b.on_show(7, false);
    assert_ne!(
        wm.get_window_attributes(child)?.reply()?.map_state,
        MapState::VIEWABLE
    );
    b.on_show(7, true);
    assert_eq!(
        wm.get_window_attributes(child)?.reply()?.map_state,
        MapState::VIEWABLE
    );
    assert!(output.attached());
    assert_eq!(b.pin_output(7).unwrap().descriptor(), descriptor);
    // Stall a creator after lookup. Destroy must return without waiting for it;
    // even a failed creation may still read the descriptor on its way out.
    let (resume, detached) = mpsc::channel();
    let creator = thread::spawn(move || {
        detached.recv().unwrap();
        assert!(!output.attached());
        let d = unsafe { &*(output.descriptor() as *const DxgiXcbWindow) };
        assert_eq!(d.width.load(Ordering::Acquire), 401);
    });
    assert_eq!(b.call(move |s| grab(&s.conn, child))?, GrabStatus::SUCCESS);
    b.on_destroy(7);
    assert_eq!(grab(&wm, root)?, GrabStatus::SUCCESS);
    wm.ungrab_pointer(x11rb::CURRENT_TIME)?.check()?;
    assert!(b.pin_output(7).is_none());
    assert_eq!(
        wm.get_window_attributes(parent)?.reply()?.map_state,
        MapState::UNMAPPED
    );
    assert_eq!(wm.query_tree(child)?.reply()?.parent, parent);
    drop(b); // releasing the backend must not disconnect the creator's connection
    resume.send(())?;
    creator.join().unwrap();
    assert!(wm.get_geometry(child)?.reply().is_err());
    Ok(())
}

#[test]
#[ignore = "private Xvfb RandR gate"]
fn matched_output_overrides_windowed() -> Result<()> {
    private_display();
    let mut b = X11Backend::new()?;
    b.on_create(1, 320, 240, "output");
    let wanted = b.messages.size.lock().unwrap().unwrap();
    assert_eq!(
        (wanted.message, wanted.lparam),
        (WM_SIZE, makelong(1280, 720))
    );
    b.call(|s| {
        let parent = s.wins[&1].parent;
        let hints = x11rb::properties::WmSizeHints::get_normal_hints(&s.conn, parent)?
            .reply()?
            .unwrap();
        assert!(matches!(
            hints.position,
            Some((
                x11rb::properties::WmSizeHintsSpecification::UserSpecified,
                0,
                0
            ))
        ));
        let g = s.conn.get_geometry(parent)?.reply()?;
        assert_eq!((g.x, g.y, g.width, g.height), (0, 0, 1280, 720));
        let state = s
            .conn
            .get_property(false, parent, s.atoms._NET_WM_STATE, AtomEnum::ATOM, 0, 64)?
            .reply()?;
        assert_eq!(
            state.value32().unwrap().collect::<Vec<_>>(),
            [s.atoms._NET_WM_STATE_FULLSCREEN]
        );
        Ok(())
    })
}

#[test]
#[ignore = "private Xvfb reader lifecycle gate"]
fn idle_reader_stops_and_disconnects() -> Result<()> {
    private_display();
    let mut b = X11Backend::new()?;
    b.on_create(2, 480, 320, "stop");
    let id = b.call(|s| Ok(s.wins[&2].parent))?;
    b.on_create(3, 480, 320, "pinned");
    b.on_show(3, true);
    let pinned = b.call(|s| Ok(s.wins[&3].parent))?;
    let output = b.pin_output(3).unwrap();
    let (wm, _) = XCBConnection::connect(None)?;
    let (done, rx) = mpsc::channel();
    thread::spawn(move || {
        drop(b);
        done.send(()).unwrap()
    });
    rx.recv_timeout(Duration::from_secs(2))?;
    assert!(wm.get_geometry(id)?.reply().is_err());
    assert!(!output.attached());
    assert_eq!(
        wm.get_window_attributes(pinned)?.reply()?.map_state,
        MapState::UNMAPPED
    );
    drop(output);
    assert!(wm.get_geometry(pinned)?.reply().is_err());
    Ok(())
}

#[test]
#[ignore = "XTEST and a second client on private Xvfb"]
fn capture_focus_and_keys() -> Result<()> {
    use crate::wsi::{set_key_observer, KeyEvent::*};
    use gameinput::mnk;
    use x11rb::protocol::xtest::ConnectionExt as _;
    static KEYS: Mutex<Vec<crate::wsi::KeyEvent>> = Mutex::new(Vec::new());
    assert!(set_key_observer(|e| KEYS.lock().unwrap().push(e)));
    private_display();
    let playing = || {
        mnk::camera_pull(
            mnk::Title::Playing {
                seat: mnk::Seat::None,
                wheel: false,
            },
            0,
        )
    };
    assert!(mnk::enable(Default::default()));
    let mut b = X11Backend::with_sink(|_| {})?;
    let (c, i) = XCBConnection::connect(None)?;
    let root = c.setup().roots[i].root;
    let fake = |ty, detail| -> Result<()> {
        c.xtest_fake_input(ty, detail, 0, root, 0, 0, 0)?.check()?;
        Ok(())
    };
    b.on_create(1, 640, 480, "Input fixture");
    b.on_show(1, true);
    b.set_content_size(1, 1920, 1080);
    let (parent, child) = b.call(|s| Ok((s.wins[&1].parent, s.wins[&1].child)))?;
    c.warp_pointer(0u32, child, 0, 0, 0, 0, 100, 100)?.check()?;
    until(|| b.call(|s| Ok(s.pointer.over == Some(1))).unwrap());
    let grab = || -> Result<_> {
        Ok(c.grab_pointer(
            false,
            root,
            EventMask::BUTTON_PRESS | EventMask::BUTTON_RELEASE,
            GrabMode::ASYNC,
            GrabMode::ASYNC,
            0u32,
            0u32,
            0u32,
        )?
        .reply()?
        .status)
    };
    assert_eq!(grab()?, GrabStatus::SUCCESS);
    // Model a WM consuming the focus click. Held F11 is a level, not a release-capture action.
    fake(KEY_PRESS_EVENT, 95)?;
    fake(BUTTON_PRESS_EVENT, 1)?;
    playing();
    c.set_input_focus(InputFocus::PARENT, parent, 0u32)?
        .check()?;
    fake(KEY_PRESS_EVENT, 25)?;
    until(|| {
        KEYS.lock().unwrap().contains(&Key {
            code: 17,
            down: true,
        })
    });
    assert_eq!(
        *KEYS.lock().unwrap(),
        [
            Focus(true),
            Held(87),
            Key {
                code: 17,
                down: true
            }
        ]
    );
    assert!(!b.call(|s| Ok(s.input.captured || !s.input.mouse.is_empty() || !s.input.resume))?);
    fake(BUTTON_RELEASE_EVENT, 1)?;
    c.ungrab_pointer(0u32)?.check()?;
    b.poll_events(); // denial is sticky, even after the competitor lets go
    assert!(!b.call(|s| Ok(s.input.captured))?);
    fake(KEY_RELEASE_EVENT, 95)?;
    fake(BUTTON_PRESS_EVENT, 1)?;
    until(|| b.call(|s| Ok(s.input.captured)).unwrap());
    assert!(
        b.call(|s| Ok(s.input.mouse.is_empty()))?,
        "capture click fired"
    );
    assert_eq!(grab()?, GrabStatus::ALREADY_GRABBED);
    fake(BUTTON_RELEASE_EVENT, 1)?;
    playing();
    c.xtest_fake_input(MOTION_NOTIFY_EVENT, 1, 0, root, 7, -4, 0)?
        .check()?;
    let mut delta = (0., 0.);
    until(|| {
        let (d, e) = playing();
        delta.0 += d;
        delta.1 += e;
        delta != (0., 0.)
    });
    assert_eq!(delta, (7., -4.));
    fake(BUTTON_PRESS_EVENT, 3)?;
    until(|| b.call(|s| Ok(!s.input.mouse.is_empty())).unwrap());
    c.set_input_focus(InputFocus::PARENT, child, 0u32)?
        .check()?;
    fake(KEY_PRESS_EVENT, 95)?;
    until(|| {
        b.call(|s| Ok(!s.input.captured && !s.input.resume))
            .unwrap()
    });
    // Simulate detectable-repeat presses spanning separate reader bursts.
    let repeat = |key| -> Result<()> {
        c.send_event(
            false,
            parent,
            EventMask::KEY_PRESS,
            KeyPressEvent {
                response_type: KEY_PRESS_EVENT,
                event: parent,
                detail: key,
                ..Default::default()
            },
        )?
        .check()?;
        Ok(())
    };
    repeat(95)?;
    fake(KEY_RELEASE_EVENT, 95)?;
    fake(BUTTON_RELEASE_EVENT, 3)?;
    assert_eq!(grab()?, GrabStatus::SUCCESS);
    c.ungrab_pointer(0u32)?.check()?;
    fake(BUTTON_PRESS_EVENT, 1)?;
    fake(BUTTON_RELEASE_EVENT, 1)?;
    until(|| b.call(|s| Ok(s.input.captured)).unwrap());
    let sens = mnk::sensitivity();
    fake(KEY_PRESS_EVENT, 35)?;
    until(|| mnk::sensitivity() != sens);
    let once = mnk::sensitivity();
    repeat(35)?;
    fake(KEY_RELEASE_EVENT, 35)?;
    until(|| {
        KEYS.lock().unwrap().contains(&Key {
            code: 27,
            down: false,
        })
    });
    assert_eq!(mnk::sensitivity(), once);
    assert_eq!(
        KEYS.lock()
            .unwrap()
            .iter()
            .filter(|e| **e
                == Key {
                    code: 87,
                    down: true
                })
            .count(),
        1
    );
    assert_eq!(
        KEYS.lock()
            .unwrap()
            .iter()
            .filter(|e| **e
                == Key {
                    code: 27,
                    down: true
                })
            .count(),
        1
    );
    // No motion or button traffic: the title alone changes both ways.
    playing();
    b.poll_events();
    ui::confirm(ui::Mode::Map, 91);
    b.poll_events();
    assert!(!b.call(|s| Ok(s.input.captured))?);
    ui::cancel();
    playing();
    b.poll_events();
    assert!(b.call(|s| Ok(s.input.captured))?);
    c.set_input_focus(InputFocus::PARENT, root, 0u32)?.check()?;
    until(|| {
        b.call(|s| {
            Ok(!s.input.focused
                && !s.input.captured
                && s.input.pressed.is_empty()
                && s.input.mouse.is_empty())
        })
        .unwrap()
    });
    assert_eq!(grab()?, GrabStatus::SUCCESS);
    c.ungrab_pointer(0u32)?.check()?;
    c.set_input_focus(InputFocus::PARENT, parent, 0u32)?
        .check()?;
    until(|| b.call(|s| Ok(s.input.captured)).unwrap());
    fake(BUTTON_PRESS_EVENT, 3)?;
    until(|| b.call(|s| Ok(!s.input.mouse.is_empty())).unwrap());
    b.on_show(1, false);
    until(|| {
        b.call(|s| Ok(!s.input.focused && !s.input.captured))
            .unwrap()
    });
    assert_eq!(grab()?, GrabStatus::SUCCESS);
    fake(BUTTON_RELEASE_EVENT, 3)?;
    assert!(b.call(|s| Ok(s.input.mouse.is_empty()))?);
    fake(KEY_RELEASE_EVENT, 25)?;
    assert_eq!(
        KEYS.lock()
            .unwrap()
            .iter()
            .filter(|e| **e == Focus(false))
            .count(),
        2
    );
    let pin = b.pin_output(1).unwrap();
    b.call(|s| {
        // Lose the transport during captured-window teardown. The ungrab and
        // unmap fail, but neither failure may leave the output attached.
        s.wins.get_mut(&1).unwrap().active = true;
        s.focused = Some(1);
        s.input.set_captured(true);
        // SAFETY: this fixture owns the live connection; shutdown does not close its fd.
        assert_eq!(
            unsafe { libc::shutdown(s.conn.as_raw_fd(), libc::SHUT_RDWR) },
            0
        );
        assert!(s.destroy(1).is_err());
        assert!(!s.input.captured);
        assert!(!s.wins.contains_key(&1));
        Ok(())
    })?;
    assert!(!pin.attached());
    Ok(())
}

#[test]
#[ignore = "private Xvfb with recorded fractional XI scroll packets (XTEST has no ScrollClass)"]
fn wheel_routes_and_resize() -> Result<()> {
    use gameinput::mnk;
    use x11rb::protocol::xinput as xi;
    private_display();
    assert!(mnk::enable(Default::default()));
    let mut b = X11Backend::with_sink(|_| {})?;
    let (c, _) = XCBConnection::connect(None)?;
    b.on_create(1, 640, 480, "Wheel fixture");
    b.on_show(1, true);
    b.set_content_size(1, 1920, 1080);
    let (parent, child) = b.call(|s| Ok((s.wins[&1].parent, s.wins[&1].child)))?;
    c.warp_pointer(0u32, child, 0, 0, 0, 0, 32, 32)?.check()?;
    mnk::camera_pull(
        mnk::Title::Playing {
            seat: mnk::Seat::None,
            wheel: false,
        },
        0,
    );
    c.set_input_focus(InputFocus::PARENT, parent, 0u32)?
        .check()?;
    until(|| b.call(|s| Ok(s.input.captured)).unwrap());
    fn scroll(s: &mut Server) -> u16 {
        let d = s.devices.as_mut().unwrap();
        let src = 88;
        let valuator = xi::DeviceClassDataValuator {
            number: 35,
            mode: xi::ValuatorMode::RELATIVE,
            label: 0,
            min: Default::default(),
            max: Default::default(),
            resolution: 1,
            value: Default::default(),
        };
        let wheel = xi::DeviceClassDataScroll {
            number: 35,
            scroll_type: xi::ScrollType::VERTICAL,
            increment: xi::Fp3232 {
                integral: 2,
                frac: 0,
            },
            flags: Default::default(),
        };
        d.changed(
            src,
            &[
                xi::DeviceClassData::Valuator(valuator),
                xi::DeviceClassData::Scroll(wheel),
            ]
            .map(|data| xi::DeviceClass {
                len: 0,
                sourceid: src,
                data,
            }),
        );
        d.master
    }
    let first = b.call(|s| {
        let master = scroll(s);
        let seq = s.pointer.since;
        let turn = xi::RawMotionEvent {
            deviceid: master,
            sourceid: 88,
            valuator_mask: vec![0, 8],
            axisvalues_raw: vec![xi::Fp3232 {
                integral: -1,
                frac: 0,
            }],
            ..Default::default()
        };
        let tick = xi::RawButtonPressEvent {
            detail: 4,
            flags: xi::PointerEventFlags::POINTER_EMULATED,
            ..turn.clone()
        };
        assert_eq!(s.capture_sample(turn.clone(), true, seq - 1), None);
        assert_eq!(
            s.capture_sample(
                xi::RawMotionEvent {
                    deviceid: 88,
                    ..turn.clone()
                },
                true,
                seq
            ),
            None
        );
        assert_eq!(
            s.capture_sample(turn.clone(), true, seq),
            Some(([0.; 2], 0))
        );
        assert_eq!(s.capture_sample(turn, true, seq), Some(([0.; 2], 1)));
        assert_eq!(
            s.capture_sample(tick.clone(), false, seq),
            Some(([0.; 2], 0))
        );
        for (detail, n) in [(4, 1), (5, -1), (6, 0), (7, 0)] {
            assert_eq!(
                s.capture_sample(
                    xi::RawButtonPressEvent {
                        detail,
                        flags: Default::default(),
                        ..tick.clone()
                    },
                    false,
                    seq
                ),
                Some(([0.; 2], n))
            );
        }
        Ok(seq)
    })?;
    ui::confirm(ui::Mode::Map, 42);
    b.poll_events();
    assert!(!b.call(|s| Ok(s.input.captured))?);
    // set_mouse_captured(false) invalidates the old route, as on Wayland.
    ui::confirm(ui::Mode::Map, 42);
    fn local(s: &Server, child: u32, x: f64, y: f64) -> xi::MotionEvent {
        xi::MotionEvent {
            event: child,
            event_x: (x * 65536.) as i32,
            event_y: (y * 65536.) as i32,
            deviceid: s.devices.as_ref().unwrap().master,
            sourceid: 88,
            ..Default::default()
        }
    }
    b.call(move |s| {
        scroll(s);
        let seq = u64::MAX;
        let base = local(s, child, 32.25, 33.5);
        s.xi_window(
            xi::MotionEvent {
                valuator_mask: vec![0, 8],
                axisvalues: vec![xi::Fp3232 {
                    integral: -2,
                    frac: 0,
                }],
                ..base.clone()
            },
            None,
            seq,
        )?;
        let tick = xi::ButtonPressEvent {
            detail: 4,
            flags: xi::PointerEventFlags::POINTER_EMULATED,
            ..base.clone()
        };
        s.xi_window(tick.clone(), Some(true), seq)?;
        s.xi_window(tick, Some(false), seq)?;
        let service = || {
            ui::service_wheel(
                ui::Mode::Map,
                42,
                |_| Some([0., 0., 16., 9.]),
                |work, _| {
                    assert_eq!(work.steps, 1);
                    assert_eq!(work.pivot.client, [32.25, 93.5]);
                    true
                },
            )
        };
        assert!(service());
        assert!(!service(), "double-counted emulated wheel");
        // The map also accepts real wheel buttons. Releases and horizontal buttons do not zoom.
        for (detail, down) in [(4, true), (4, false), (6, true), (7, true)] {
            s.xi_window(
                xi::ButtonPressEvent {
                    detail,
                    ..base.clone()
                },
                Some(down),
                seq,
            )?;
        }
        assert!(service());
        assert!(!service());
        s.xi_window(local(s, child, 640. - 0.125, 360. - 0.125), None, seq)?;
        Ok(())
    })?;
    let old = ui::take(ui::Mode::Map, 42).unwrap();
    assert_eq!(old.position.client, [639.875, 419.875]);
    c.configure_window(parent, &ConfigureWindowAux::new().width(999).height(301))?
        .check()?;
    until(|| b.client_size(1) == Some((999, 301)));
    assert!(!ui::valid(old));
    ui::confirm(ui::Mode::Map, 42);
    b.call(move |s| {
        for down in [true, false] {
            s.xi_window(
                xi::ButtonPressEvent {
                    detail: 1,
                    ..local(s, child, 534.875, 300.875)
                },
                Some(down),
                u64::MAX,
            )?;
        }
        let p = ui::take(ui::Mode::Map, 42).unwrap().position;
        assert_eq!(p.client, [766.875, 300.875]);
        for (x, y) in [(535., 300.875), (534.875, 301.)] {
            s.xi_window(local(s, child, x, y), None, u64::MAX)?;
            assert!(ui::take(ui::Mode::Map, 42).is_none());
        }
        Ok(())
    })?;
    let old_serial = b.call(|s| Ok(s.wins[&1].layout_since))?;
    b.set_content_size(1, 3840, 2160); // Same displayed rectangle, different title output.
    ui::confirm(ui::Mode::Map, 42);
    b.call(move |s| {
        s.xi_window(local(s, child, 128., 128.), None, old_serial)?;
        assert!(ui::take(ui::Mode::Map, 42).is_none());
        s.xi_window(local(s, child, 128., 128.), None, u64::MAX)?;
        assert_eq!(
            ui::take(ui::Mode::Map, 42).unwrap().position.output,
            [3840, 2160]
        );
        Ok(())
    })?;
    ui::cancel();
    mnk::camera_pull(
        mnk::Title::Playing {
            seat: mnk::Seat::None,
            wheel: false,
        },
        0,
    );
    b.poll_events();
    b.call(move |s| {
        assert!(s.input.captured && s.pointer.since > first);
        let master = scroll(s);
        assert_eq!(
            s.capture_sample(
                xi::RawMotionEvent {
                    deviceid: master,
                    sourceid: 88,
                    ..Default::default()
                },
                true,
                first
            ),
            None
        );
        let held = s.pointer.since;
        s.event(
            Event::XinputHierarchy(xi::HierarchyEvent {
                flags: xi::HierarchyMask::SLAVE_ADDED,
                ..Default::default()
            }),
            u64::MAX,
        )?;
        assert_eq!(
            s.pointer.since, held,
            "adding a device must not interrupt a live grab"
        );
        s.event(
            Event::XinputHierarchy(xi::HierarchyEvent {
                flags: xi::HierarchyMask::DEVICE_DISABLED,
                ..Default::default()
            }),
            u64::MAX,
        )?;
        assert!(!s.input.captured);
        s.follow()?;
        assert!(
            !s.input.captured,
            "device gone: no recapture without fresh window input"
        );
        Ok(())
    })
}

#[test]
#[ignore = "private Xvfb, core-only UI and legacy key-repeat adapter"]
fn core_ui_and_legacy_repeat() -> Result<()> {
    use crate::wsi::{set_key_observer, KeyEvent::*};
    use x11rb::protocol::xtest::ConnectionExt as _;
    private_display();
    assert!(gameinput::mnk::enable(Default::default()));
    static KEYS: Mutex<Vec<crate::wsi::KeyEvent>> = Mutex::new(Vec::new());
    assert!(set_key_observer(|e| KEYS.lock().unwrap().push(e)));
    let mut b = X11Backend::with_sink(|_| {})?;
    let (c, i) = XCBConnection::connect(None)?;
    let root = c.setup().roots[i].root;
    // Xvfb supports both extensions. Exercise the negotiated fallback at
    // window creation; no test-only backend switch or inherited display.
    b.call(|s| {
        s.devices = None;
        s.input.mouse_look = false;
        s.keyboard.detectable = false;
        Ok(())
    })?;
    b.on_create(1, 640, 480, "Core input fixture");
    b.on_show(1, true);
    b.set_content_size(1, 1920, 1080);
    let (parent, child) = b.call(|s| Ok((s.wins[&1].parent, s.wins[&1].child)))?;
    c.warp_pointer(0u32, child, 0, 0, 0, 0, 100, 100)?.check()?;
    c.set_input_focus(InputFocus::PARENT, parent, 0u32)?
        .check()?;
    c.xtest_fake_input(KEY_PRESS_EVENT, 25, 0, root, 0, 0, 0)?
        .check()?;
    until(|| {
        KEYS.lock().unwrap().contains(&Key {
            code: 17,
            down: true,
        })
    });
    b.call(move |s| {
        let e = KeyPressEvent {
            event: parent,
            time: 111,
            detail: 25,
            ..Default::default()
        };
        s.ordered(
            Event::KeyRelease(KeyReleaseEvent {
                response_type: KEY_RELEASE_EVENT,
                ..e
            }),
            100,
        )?;
        assert!(s.keyboard.release.is_some());
        s.ordered(Event::KeyPress(e), 101)
    })?;
    c.xtest_fake_input(KEY_RELEASE_EVENT, 25, 0, root, 0, 0, 0)?
        .check()?;
    until(|| {
        KEYS.lock().unwrap().contains(&Key {
            code: 17,
            down: false,
        })
    });
    assert_eq!(
        *KEYS.lock().unwrap(),
        [
            Focus(true),
            Key {
                code: 17,
                down: true
            },
            Key {
                code: 17,
                down: false
            }
        ]
    );
    ui::confirm(ui::Mode::Map, 4);
    for (ty, detail) in [
        (BUTTON_PRESS_EVENT, 5),
        (BUTTON_RELEASE_EVENT, 5),
        (BUTTON_PRESS_EVENT, 1),
    ] {
        c.xtest_fake_input(ty, detail, 0, root, 0, 0, 0)?.check()?;
    }
    until(|| {
        ui::service_wheel(
            ui::Mode::Map,
            4,
            |_| Some([0., 0., 16., 9.]),
            |w, _| {
                assert_eq!(w.steps, -1);
                assert_eq!(w.pivot.client, [100., 160.]);
                true
            },
        )
    });
    c.warp_pointer(0u32, child, 0, 0, 0, 0, 200, 200)?.check()?;
    let mut drag = None;
    until(|| {
        drag = ui::take(ui::Mode::Map, 4).filter(|w| w.drag.is_some());
        drag.is_some()
    });
    c.set_input_focus(InputFocus::PARENT, root, 0u32)?.check()?;
    until(|| !ui::valid(drag.unwrap()));
    assert!(ui::session().is_none());
    Ok(())
}
