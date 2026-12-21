//! Copy the plain velocity representation only. No script reference is manufactured, no
//! physics lock or native is called, and no title address survives a sample.

use super::Player;
/// The speed line's state (larp-gpu's perf panel showed it; vkx keeps it for a reader of its own).
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum VehicleSpeed {
    Hidden,
    Unverified,
    NoReading,
    Reading { value: u16, mph: bool, at: std::time::Instant },
}

static SPEED: std::sync::Mutex<VehicleSpeed> = std::sync::Mutex::new(VehicleSpeed::Hidden);

/// Records the speed line's state.
pub fn set_vehicle_speed(status: VehicleSpeed) {
    *SPEED.lock().unwrap_or_else(|e| e.into_inner()) = status;
}

/// The speed line as text: none while hidden, a dash without a fresh checked reading.
pub fn vehicle_speed_text() -> Option<String> {
    speed_text(*SPEED.lock().unwrap_or_else(|e| e.into_inner()), std::time::Instant::now())
}

fn speed_text(status: VehicleSpeed, now: std::time::Instant) -> Option<String> {
    match status {
        VehicleSpeed::Hidden => None,
        VehicleSpeed::Unverified => Some("unverified build/path".into()),
        VehicleSpeed::Reading { value, mph, at } if now.saturating_duration_since(at).as_millis() < 500 =>
            Some(format!("{value} {}", if mph { "mph" } else { "km/h" })),
        _ => Some("—".into()),
    }
}

#[test]
fn a_stalled_cheat_tick_does_not_leave_an_old_speed_on_screen() {
    use std::time::{Duration, Instant};
    let at = Instant::now();
    let speed = VehicleSpeed::Reading { value: 31, mph: true, at };
    assert_eq!(speed_text(speed, at).as_deref(), Some("31 mph"));
    assert_eq!(speed_text(speed, at + Duration::from_millis(500)).as_deref(), Some("—"));
    assert_eq!(speed_text(VehicleSpeed::Hidden, at), None);
}
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
pub(super) enum Units {
    Kmh,
    Mph,
}

impl Units {
    pub(super) fn setting(value: Option<&str>) -> Option<Self> {
        match value {
            Some("1") => Some(Self::Kmh),
            Some("mph") => Some(Self::Mph),
            _ => None,
        }
    }
}

// A stale component can be unmapped. Ask the kernel for a complete copy; a short read
// is not data. Only bytes are copied, not Rust objects or references into the title.
fn copy<const N: usize>(base: usize, offset: usize) -> Option<[u8; N]> {
    if base == 0 {
        return None;
    }
    let addr = base.checked_add(offset)?;
    addr.checked_add(N)?;
    let mut bytes = [0; N];
    let local = libc::iovec {
        iov_base: bytes.as_mut_ptr().cast(),
        iov_len: N,
    };
    let remote = libc::iovec {
        iov_base: addr as *mut _,
        iov_len: N,
    };
    let n = unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) };
    (n == N as isize).then_some(bytes)
}

fn u32_at(addr: usize, offset: usize) -> Option<u32> {
    copy(addr, offset).map(u32::from_le_bytes)
}
fn u16_at(addr: usize, offset: usize) -> Option<usize> {
    let v = u16::from_le_bytes(copy(addr, offset)?);
    (v != u16::MAX).then_some(v as usize)
}
fn word(b: &[u8], at: usize) -> usize {
    usize::from_le_bytes(b[at..at + 8].try_into().unwrap())
}
fn dword(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
fn ptr(addr: usize, offset: usize) -> Option<usize> {
    let p = usize::from_le_bytes(copy(addr, offset)?);
    (p != 0).then_some(p)
}

struct Pools {
    entities: usize,
    ped: usize,
    components: usize,
}

impl Pools {
    fn at(base: usize) -> Self {
        Self { entities: base + 0xABBE7C0, ped: base + 0xABBEECC, components: base + 0xABBF3B0 }
    }

    fn live(&self, address: usize, h: u32) -> bool {
        let check = || {
            let index = (h & 0x1ffff) as usize;
            if index == 0x1ffff {
                return None;
            }
            let pool = ptr(self.entities, 8 * ((h >> 17 & 31) as usize))?;
            let header = copy::<0x34>(pool, 0)?;
            let state = u32_at(word(&header, 0x28), index * 4)?;
            let mask = dword(&header, 0x30);
            let base = word(&header, 0);
            let stride = dword(&header, 8) as usize;
            Some(
                base != 0
                    && stride != 0
                    && (state >> 17 & 1023) == h >> 22
                    && state & mask == mask
                    && base.checked_add(index.checked_mul(stride)?)? == address,
            )
        };
        check() == Some(true)
    }

    fn coordinate_entity(&self, player: Player) -> Option<(usize, u32)> {
        if player.handle >> 17 & 31 != 3 || !self.live(player.ped, player.handle) {
            return None;
        }
        let ped = copy::<0x24>(self.ped, 0)?; // globals read by +0x4DD7540
        if dword(&ped, 0) <= 0x47 {
            return None;
        }
        let row = (player.handle & 0x1ffff) as usize * dword(&ped, 0) as usize;
        let component = u16_at(word(&ped, 12), (row + 0x47) * 2)?;
        let col = copy::<16>(word(&ped, 28), 0x470)?;
        if word(&col, 0) == 0 || word(&col, 8) == 0 {
            return None;
        }
        let addr = word(&col, 0).checked_add(component.checked_mul(word(&col, 8))?)?;
        if ptr(addr, 8)? & !15 != player.ped {
            return None;
        }
        // Only the occupied-seat branch. Don't use the alternate vehicle at +0x8e8.
        if u32_at(addr, 0x10)? & 0x20 == 0 {
            return Some((player.ped, player.handle));
        }
        let vehicle = ptr(addr, 0x898)?;
        // Type 3 redirects the transform through a ped; accept only the direct type.
        if copy::<1>(vehicle, 0x30)? != [2] {
            return None;
        }
        let handle = u32_at(vehicle, 0x9c)?;
        self.live(vehicle, handle).then_some((vehicle, handle))
    }

    fn route(&self, player: Player) -> Option<Route> {
        let (vehicle, h) = self.coordinate_entity(player)?;
        if vehicle == player.ped { return None; }
        let pool = copy::<0x78>(self.components, (h >> 17 & 31) as usize * 0x238)?;
        let width = dword(&pool, 0x14) as usize;
        let row = (h & 0x1ffff) as usize * width;
        let index = |field: usize| {
            let col = pool[field] as usize;
            if width == 0 || col == 255 || col >= width {
                return None;
            }
            u16_at(word(&pool, 0x20), (row + col) * 2)
        };
        index(0x77)?; // type check in the vehicle native also requires this column's backing
        ptr(word(&pool, 0x30), pool[0x77] as usize * 16)?;
        let physics = index(0x66)?;
        let col = copy::<16>(word(&pool, 0x30), pool[0x66] as usize * 16)?;
        if word(&col, 0) == 0 || word(&col, 8) == 0 {
            return None;
        }
        let component = word(&col, 0).checked_add(physics.checked_mul(word(&col, 8))?)?;
        let owner = ptr(component, 8)? & !15;
        if owner != vehicle {
            return None;
        }
        let body = ptr(owner, 0x38)?;
        let desc = copy::<0x40>(body, 0)?;
        // Don't emulate the synchronized/interpolated branches of +0x4E40A00.
        if word(&desc, 0x38) != 0 || desc[0x1a] & 0x20 != 0 {
            return None;
        }
        let direct = word(&desc, 0x28);
        let (source, offset) = if direct != 0 {
            (direct, 0x80)
        } else {
            (word(&desc, 0x20), 0xd0)
        };
        if source == 0 {
            return None;
        }
        Some(Route {
            vehicle,
            handle: h,
            component,
            body,
            velocity: source.checked_add(offset)?,
        })
    }

    fn sample(&self, player: Player) -> Option<Sample> {
        let route = self.route(player)?;
        let v = copy::<12>(route.velocity, 0)?;
        let packed = copy::<16>(route.vehicle, 0x70)?;
        (self.route(player)? == route).then(|| Sample::decode(route.handle, &v, &packed))
    }
}

fn unpack_position(packed: &[u8; 16]) -> [f64; 3] {
    let mut position = [0, 4, 8].map(|i| f32::from_bits(dword(packed, i)) as f64);
    for (axis, at) in [12, 14].into_iter().enumerate() {
        position[axis] += 32.0 * f64::from(i16::from_le_bytes([packed[at], packed[at + 1]]));
    }
    position
}

impl Sample {
    fn decode(handle: u32, v: &[u8; 12], packed: &[u8; 16]) -> Self {
        let xyz = |b: &[u8]| [0, 4, 8].map(|i| f32::from_bits(dword(b, i)) as f64);
        let [x, y, z] = xyz(v);
        let position = unpack_position(packed);
        Self {
            handle,
            position,
            mps: x.hypot(y).hypot(z),
        }
    }
}

#[derive(PartialEq, Eq)]
struct Route {
    vehicle: usize,
    handle: u32,
    component: usize,
    body: usize,
    velocity: usize,
}

pub(super) fn read(base: usize, player: Player) -> Option<Sample> {
    Pools::at(base).sample(player)
}

#[derive(Clone, Copy)]
pub(super) struct Sample {
    handle: u32,
    position: [f64; 3],
    mps: f64,
}

#[derive(Default)]
pub(super) struct Meter {
    previous: Option<(Instant, Sample)>,
}

impl Meter {
    pub(super) const fn new() -> Self {
        Self { previous: None }
    }

    pub(super) fn tick(
        &mut self,
        units: Units,
        now: Instant,
        read: impl FnOnce() -> Option<Sample>,
    ) -> VehicleSpeed {
        let current = read()
            .filter(|s| s.position.iter().all(|v| v.is_finite()) && (0.0..=300.0).contains(&s.mps));
        let previous = std::mem::replace(&mut self.previous, current.map(|s| (now, s)));
        let (Some((before, old)), Some(s)) = (previous, current) else {
            return VehicleSpeed::NoReading;
        };
        let dt = now.saturating_duration_since(before);
        if old.handle != s.handle
            || !(Duration::from_millis(1)..=Duration::from_millis(250)).contains(&dt)
        {
            return VehicleSpeed::NoReading;
        }
        let [dx, dy, dz] = std::array::from_fn(|i| s.position[i] - old.position[i]);
        let measured = dx.hypot(dy).hypot(dz) / dt.as_secs_f64();
        // Compare m/s before rounding. A pause, teleport or unsupported simulation rate
        // should blank the line, not turn displacement into a substitute speed.
        if (measured - s.mps).abs() > 0.25 + 0.12 * s.mps {
            return VehicleSpeed::NoReading;
        }
        let mph = matches!(units, Units::Mph);
        let value = if mph { s.mps / 0.44704 } else { s.mps * 3.6 };
        VehicleSpeed::Reading {
            value: value.round() as u16,
            mph,
            at: now,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speed_uses_all_three_velocity_axes_and_signed_xy_cells() {
        let mut v = [0; 12];
        let mut p = [0; 16];
        for (i, n) in [3f32, 4., -12.].into_iter().enumerate() {
            v[4 * i..4 * i + 4].copy_from_slice(&n.to_le_bytes());
            p[4 * i..4 * i + 4].copy_from_slice(&n.to_le_bytes());
        }
        p[12..14].copy_from_slice(&(-2i16).to_le_bytes());
        p[14..].copy_from_slice(&3i16.to_le_bytes());
        let s = Sample::decode(123, &v, &p);
        assert_eq!(
            (s.mps, s.position, s.handle),
            (13.0, [-61.0, 100.0, -12.0], 123)
        );
    }

    #[test]
    fn speed_requires_displacement_from_the_same_vehicle_and_reads_once_per_tick() {
        let now = Instant::now();
        let mut meter = Meter::new();
        let mut reads = 0;
        let mut tick = |ms, handle, x, mps, units| {
            meter.tick(units, now + Duration::from_millis(ms), || {
                reads += 1;
                Some(Sample {
                    handle,
                    position: [x, 0.0, 0.0],
                    mps,
                })
            })
        };
        assert!(matches!(
            tick(0, 0, 0.0, 10.0, Units::Kmh),
            VehicleSpeed::NoReading
        ));
        assert!(matches!(
            tick(100, 0, 1.0, 10.0, Units::Kmh),
            VehicleSpeed::Reading {
                value: 36,
                mph: false,
                ..
            }
        ));
        assert!(matches!(
            tick(200, 0, 2.0, 10.0, Units::Mph),
            VehicleSpeed::Reading {
                value: 22,
                mph: true,
                ..
            }
        ));
        assert!(matches!(
            tick(300, 0, 3.0, 0.0, Units::Kmh),
            VehicleSpeed::NoReading
        ));
        assert!(matches!(
            tick(400, 0, 4.0, 50.0, Units::Kmh),
            VehicleSpeed::NoReading
        ));
        assert!(matches!(
            tick(500, 1 << 22, 5.0, 10.0, Units::Kmh),
            VehicleSpeed::NoReading
        ));
        assert!(matches!(
            tick(1500, 1 << 22, 15.0, 10.0, Units::Kmh),
            VehicleSpeed::NoReading
        ));
        assert!(matches!(
            tick(1600, 1 << 22, f64::NAN, 0.0, Units::Kmh),
            VehicleSpeed::NoReading
        ));
        assert_eq!(reads, 8);
    }
}
