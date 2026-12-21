//! Select raw events for masters, never both masters and slaves, then filter
//! to the core client pointer. In XI 2.0 raw sourceid is undefined:
//! use the master's ordered DeviceChanged classes instead.
use super::*;
use x11rb::protocol::xinput::{
    self as xi, ConnectionExt as _, DeviceClassData as Class, XIEventMask as Mask,
};

fn fp(v: xi::Fp3232) -> f64 {
    f64::from(v.integral) + f64::from(v.frac) / 4294967296.
}
fn packed<'a>(
    mask: &'a [u32],
    values: &'a [xi::Fp3232],
) -> impl Iterator<Item = (usize, f64)> + 'a {
    mask.iter()
        .enumerate()
        .flat_map(|(word, &bits)| {
            (0..32)
                .filter(move |bit| bits & (1 << bit) != 0)
                .map(move |bit| word * 32 + bit)
        })
        .zip(values.iter().copied().map(fp))
}
#[derive(Default)]
pub(super) struct Axes {
    xy: [Option<usize>; 2],
    scroll: Option<Scroll>,
}
struct Scroll {
    axis: usize,
    inc: f64,
    relative: bool,
    since: u64,
    cooked: Option<f64>,
    raw: Option<f64>,
}
impl Axes {
    fn new(classes: &[xi::DeviceClass], labels: [Atom; 2], smooth: bool) -> Self {
        let mut a = Self::default();
        for c in classes {
            if let Class::Valuator(v) = &c.data {
                if v.mode == xi::ValuatorMode::RELATIVE {
                    for (i, &label) in labels.iter().enumerate() {
                        if v.label == label {
                            a.xy[i] = Some(usize::from(v.number));
                        }
                    }
                }
            }
        }
        if smooth {
            for c in classes {
                if let Class::Scroll(s) = &c.data {
                    if s.scroll_type != xi::ScrollType::VERTICAL || fp(s.increment) == 0. {
                        continue;
                    }
                    if let Some(v) = classes.iter().find_map(|c| match &c.data {
                        Class::Valuator(v) if v.number == s.number => Some(v),
                        _ => None,
                    }) {
                        a.scroll = Some(Scroll {
                            axis: usize::from(v.number),
                            inc: fp(s.increment),
                            relative: v.mode == xi::ValuatorMode::RELATIVE,
                            since: 0,
                            cooked: Some(fp(v.value)),
                            raw: None,
                        });
                        if s.flags & xi::ScrollFlags::PREFERRED != Default::default() {
                            break;
                        }
                    }
                }
            }
        }
        a
    }
    pub fn motion(
        &mut self,
        mask: &[u32],
        values: &[xi::Fp3232],
        raw: bool,
        serial: u64,
    ) -> ([f64; 2], f64) {
        let mut xy = [0.; 2];
        let mut steps = 0.;
        for (i, v) in packed(mask, values) {
            for (j, axis) in self.xy.iter().enumerate() {
                if raw && *axis == Some(i) {
                    xy[j] = v;
                }
            }
            if let Some(s) = self.scroll.as_mut().filter(|s| s.axis == i) {
                if serial < s.since {
                    continue;
                }
                let delta = if raw && s.relative {
                    v
                } else {
                    let last = if raw { &mut s.raw } else { &mut s.cooked };
                    last.replace(v).map_or(0., |old| v - old)
                };
                steps = -delta / s.inc;
            }
        }
        (xy, steps)
    }
    pub fn discrete(&self, detail: u32, emulated: bool) -> i32 {
        if emulated && self.scroll.is_some() {
            0
        } else {
            match detail {
                4 => 1,
                5 => -1,
                _ => 0,
            }
        }
    }
}
pub(super) struct Devices {
    pub minor: u16,
    pub master: u16,
    labels: [Atom; 2],
    pub axes: HashMap<u16, Axes>,
}
fn select(c: &XCBConnection, w: Window, deviceid: u16, mask: Mask) -> Result<()> {
    c.xinput_xi_select_events(
        w,
        &[xi::EventMask {
            deviceid,
            mask: vec![mask],
        }],
    )?
    .check()?;
    Ok(())
}
impl Devices {
    pub fn new(c: &XCBConnection, root: Window) -> Result<Self> {
        let v = c.xinput_xi_query_version(2, 1)?.reply()?;
        if v.major_version != 2 {
            return Err("requires XI 2.0 or later".into());
        }
        let label = |s| -> Result<Atom> { Ok(c.intern_atom(false, s)?.reply()?.atom) };
        let mut d = Self {
            minor: v.minor_version,
            master: 0,
            labels: [label(b"Rel X")?, label(b"Rel Y")?],
            axes: HashMap::new(),
        };
        d.refresh(c)?;
        select(
            c,
            root,
            xi::Device::ALL.into(),
            Mask::HIERARCHY | Mask::DEVICE_CHANGED,
        )?;
        Ok(d)
    }
    pub fn refresh(&mut self, c: &XCBConnection) -> Result<()> {
        let all = c.xinput_xi_query_device(xi::Device::ALL)?.reply()?;
        let p = c.xinput_xi_get_client_pointer(0u32)?.reply()?;
        self.master = if p.set {
            p.deviceid
        } else {
            all.infos
                .iter()
                .find(|i| i.type_ == xi::DeviceType::MASTER_POINTER)
                .ok_or("no XI master pointer")?
                .deviceid
        };
        self.axes.clear();
        for i in all.infos {
            self.changed(i.deviceid, &i.classes);
        }
        Ok(())
    }
    pub fn changed(&mut self, id: u16, classes: &[xi::DeviceClass]) {
        self.axes
            .insert(id, Axes::new(classes, self.labels, self.minor >= 1));
    }
    pub fn raw(&self, c: &XCBConnection, root: Window, on: bool) -> Result<()> {
        select(
            c,
            root,
            // This selection can still be removed if the old master was unplugged.
            xi::Device::ALL_MASTER.into(),
            if on {
                Mask::RAW_MOTION | Mask::RAW_BUTTON_PRESS
            } else {
                Default::default()
            },
        )
    }
    pub fn window(&self, c: &XCBConnection, w: Window, parent: bool) -> Result<()> {
        select(
            c,
            w,
            xi::Device::ALL_MASTER.into(),
            Mask::MOTION
                | Mask::BUTTON_PRESS
                | Mask::BUTTON_RELEASE
                | if parent {
                    Mask::ENTER | Mask::LEAVE
                } else {
                    Default::default()
                },
        )
    }
    pub fn raw_axes(&mut self, device: u16, source: u16) -> Option<&mut Axes> {
        if device != self.master {
            return None;
        }
        self.axes
            .get_mut(&if self.minor >= 1 { source } else { device })
    }
    // Cooked XI scroll valuators are cumulative, including motion while
    // outside this window. Rebase when entering a new delivery interval;
    // never subtract a later query value from an older queued packet.
    pub fn baseline(&mut self, c: &XCBConnection) -> Result<()> {
        if !self.axes.values().any(|a| a.scroll.is_some()) {
            return Ok(());
        }
        let query = c.xinput_xi_query_device(xi::Device::ALL)?;
        let seq = query.sequence_number();
        for info in query.reply()?.infos {
            if let Some(scroll) = self
                .axes
                .get_mut(&info.deviceid)
                .and_then(|a| a.scroll.as_mut())
            {
                let value = info.classes.iter().find_map(|cl| match &cl.data {
                    Class::Valuator(v) if usize::from(v.number) == scroll.axis => Some(fp(v.value)),
                    _ => None,
                });
                scroll.since = seq;
                scroll.cooked = value;
                scroll.raw = if scroll.relative { None } else { value };
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn axis(number: u16, label: Atom, mode: xi::ValuatorMode) -> xi::DeviceClass {
        xi::DeviceClass {
            len: 0,
            sourceid: 8,
            data: Class::Valuator(xi::DeviceClassDataValuator {
                number,
                label,
                mode,
                min: Default::default(),
                max: Default::default(),
                resolution: 1,
                value: Default::default(),
            }),
        }
    }
    #[test]
    fn raw_mask_holes_absolute_axis_and_undefined_20_source() {
        let mut d = Devices {
            minor: 0,
            master: 2,
            labels: [5, 6],
            axes: HashMap::new(),
        };
        d.changed(
            2,
            &[
                axis(0, 5, xi::ValuatorMode::ABSOLUTE),
                axis(4, 5, xi::ValuatorMode::RELATIVE),
                axis(33, 6, xi::ValuatorMode::RELATIVE),
            ],
        );
        let a = d.raw_axes(2, 0xffff).unwrap();
        let vals = [88, 77, -3, 9].map(|integral| xi::Fp3232 {
            integral,
            frac: 1 << 31,
        });
        assert_eq!(
            a.motion(&[1 | 4 | 16, 2], &vals, true, 0),
            ([-2.5, 9.5], 0.)
        );
        assert!(d.raw_axes(8, 2).is_none());
        d.minor = 1;
        assert!(d.raw_axes(2, 0xffff).is_none());
        d.changed(
            8,
            &[
                axis(0, 5, xi::ValuatorMode::ABSOLUTE),
                axis(1, 6, xi::ValuatorMode::RELATIVE),
            ],
        );
        assert_eq!(
            d.raw_axes(2, 8).unwrap().motion(&[3], &vals, true, 0),
            ([0., 77.5], 0.)
        );
    }
}
