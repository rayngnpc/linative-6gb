//! Checked read-side equivalents for the reviewed fwui image. No guest calls.
use super::{base, field, focus_path, vmethod};
pub(super) const WIDGET: u16 = 1 << 0;
pub(super) const CONTAINER: u16 = 1 << 1;
pub(super) const LIST: u16 = 1 << 2;
pub(super) const FOCUSABLE: u16 = 1 << 3;
pub(super) const FOCUS_COMPONENT: u16 = 1 << 4;
pub(super) const ITEM_DATA: u16 = 1 << 5;
pub(super) const SCROLL: u16 = 1 << 6;
pub(super) const LAYOUT_DATA: u16 = 1 << 7;
pub(super) const SCROLL_DATA: u16 = 1 << 8;
pub(super) const COMPONENT: u16 = 1 << 9;
pub(super) const DATA: u16 = 1 << 10;
const GRID_DATA: u16 = 1 << 11;
// Slot 0x18 compares the concrete class ID, then delegates to its base
// predicate. These groups are the transitive predicates in that call tree,
// not guesses based on a readable object size. Unknown classes fail closed.
fn kinds(w: u64) -> Option<u16> {
    Some(match method(w, 0x18)? {
        0x22a4d50 | 0x22b5a00 | 0x22b8610 | 0x22b9c20 | 0x22bacb0 | 0x22bb9d0 | 0x22c0400
        | 0x22c2db0 | 0x22ca480 | 0x22cb570 | 0x22cbe30 | 0x22cc540 | 0x22ccef0 | 0x2a22410
        | 0x2a22b70 | 0x2a453c0 => WIDGET,
        0x22a5ba0 | 0x22cca00 | 0x22ccb10 | 0x2a36b60 | 0x2a36c30 | 0x2a3d210 | 0x2a43600
        | 0x2a44cb0 | 0x2a44d20 | 0x2a44e70 | 0x2a44f50 | 0x2a452f0 => DATA,
        0x22a6010 | 0x22bb750 | 0x22c29d0 | 0x22c4e00 | 0x22c59c0 | 0x22cc940 | 0x2a2c600
        | 0x2a35080 | 0x2a3cd00 | 0x2a3d300 | 0x2a3d8b0 | 0x2a404b0 | 0x2a42470 | 0x2a42730
        | 0x2a427a0 | 0x2a43c50 | 0x2a80980 | 0x2a81f30 => WIDGET | CONTAINER,
        0x22f98c0 | 0x22f9a80 | 0x22fa2c0 | 0x22fa420 | 0x22fc040 | 0x22fc340 | 0x22fcc30
        | 0x230ab70 | 0x230ac10 | 0x2322690 | 0x23229a0 | 0x2322e10 | 0x23262f0 | 0x23268d0
        | 0x2326e80 | 0x2327300 | 0x23279d0 | 0x23280f0 | 0x2328530 | 0x232a010 | 0x232a050
        | 0x232a690 | 0x232d000 | 0x232d7f0 | 0x232dd10 | 0x232f5c0 | 0x23315f0 | 0x2332050
        | 0x23321c0 | 0x23327c0 | 0x23329e0 | 0x2333100 | 0x2333200 | 0x23334b0 | 0x23338f0
        | 0x2333960 | 0x2333ac0 | 0x2333ce0 | 0x2333e20 | 0x2333fc0 | 0x23340a0 | 0x2334310
        | 0x23347b0 | 0x2334b80 | 0x2335170 | 0x2335b50 | 0x23360c0 | 0x2336410 | 0x2336b80
        | 0x2337220 | 0x2337970 | 0x2337ab0 | 0x2338020 | 0x23388c0 | 0x2338a00 | 0x2338f90
        | 0x23393f0 | 0x23396c0 | 0x2339970 | 0x2339ed0 | 0x233a2b0 | 0x233a610 | 0x233a910
        | 0x233abb0 | 0x233ade0 | 0x233b100 | 0x233b3a0 | 0x233b6c0 | 0x233bb10 | 0x233bd80
        | 0x233beb0 | 0x233c250 | 0x233c370 | 0x233c4a0 | 0x233c6c0 | 0x233cee0 | 0x233d390
        | 0x233d710 | 0x233d850 | 0x233d9d0 | 0x233dea0 | 0x233e090 | 0x233ed00 | 0x233eff0
        | 0x233f3a0 | 0x233f530 | 0x233f890 | 0x233fb90 | 0x23400f0 | 0x2341080 | 0x23412c0
        | 0x2341620 | 0x2341810 | 0x2341890 | 0x2341b60 | 0x23421f0 | 0x23422f0 | 0x2342b00
        | 0x2342c90 | 0x2343480 | 0x2343600 | 0x2343800 | 0x2343ab0 | 0x2343c30 | 0x2344010
        | 0x2344660 | 0x2344720 | 0x23447e0 | 0x2344d30 | 0x2345500 | 0x2345d10 | 0x2346d10
        | 0x2346f60 | 0x2347300 | 0x2347640 | 0x2347d30 | 0x2348260 | 0x2348700 | 0x2348a00
        | 0x2348e50 | 0x234a6c0 | 0x234a810 | 0x234ab10 | 0x234b350 | 0x234b440 | 0x234cf20
        | 0x234d8e0 | 0x234da90 | 0x234dda0 | 0x234def0 | 0x234e1e0 | 0x234e680 | 0x234ede0
        | 0x234f380 | 0x234f4e0 | 0x234f680 | 0x234f8d0 | 0x234f940 | 0x234fa70 | 0x234fec0
        | 0x2350100 | 0x23505b0 | 0x2a24270 | 0x2a25bf0 | 0x2a26b50 | 0x2a26c20 | 0x2a27040 => {
            COMPONENT
        }
        0x230af30 | 0x2332850 => FOCUS_COMPONENT | COMPONENT,
        0x2a2fd50 | 0x2a34e70 => WIDGET | CONTAINER | FOCUSABLE,
        0x2a37460 | 0x2a389b0 | 0x2a3a7e0 => WIDGET | CONTAINER | LIST,
        0x2a36a30 => GRID_DATA | DATA,
        0x2a37b80 => ITEM_DATA | DATA,
        0x2a3c8d0 => LAYOUT_DATA | DATA,
        0x2a3e690 => WIDGET | CONTAINER | SCROLL,
        0x2a3fe30 => SCROLL_DATA | DATA,
        _ => return None,
    })
}
fn method(w: u64, slot: u64) -> Option<u64> {
    let b = base() as u64;
    vmethod(b, w, slot).then_some(())?;
    field::<u64>(field(w, 0)?, slot)?.checked_sub(b)
}
pub(super) fn is(w: u64, kind: u16) -> Option<bool> {
    Some(kinds(w)? & kind != 0)
}
fn component(w: u64, mut matches: impl FnMut(u64) -> Option<bool>) -> Option<u64> {
    let holder = field(w, 0x78)?;
    if holder == 0 {
        return Some(0);
    }
    let n = field::<u16>(holder, 8)?;
    if n > 256 {
        return None;
    }
    let arr = field(holder, 0)?;
    for i in 0..n {
        let c = field(arr, 8 * u64::from(i))?;
        if c != 0 && matches(c)? {
            return Some(c);
        }
    }
    Some(0)
}
pub(super) fn focusable(w: u64) -> Option<bool> {
    if is(w, FOCUSABLE)? {
        return Some(true);
    }
    let c = component(w, |c| is(c, FOCUS_COMPONENT))?;
    Some(c != 0 && field::<u8>(c, 0x3c)? & field::<u8>(w, 0x154)? != 0)
}
pub(super) fn item_id(row: u64, index: i32) -> Option<i32> {
    let data = field(row, 0xf8)?;
    if data != 0 && is(data, ITEM_DATA)? {
        field(data, 0x18)
    } else {
        Some(index)
    }
}
fn parents(w: u64) -> Option<([u64; 16], usize)> {
    let mut list = [0; 16];
    let mut node = w;
    for i in 0..list.len() {
        if !is(node, WIDGET)? || list[..i].contains(&node) {
            return None;
        }
        list[i] = node;
        node = field(node, 0x70)?;
        if node == 0 {
            return Some((list, i + 1));
        }
    }
    None
}
fn screen(n: u64) -> Option<u64> {
    let (ws, len) = parents(field(field(n, 0x30)?, 0x10)?)?;
    let top = ws[len - 1];
    (method(top, 0x1b0)? == 0x76bfb0).then_some(())?;
    field::<u64>(top, 0x1e8).filter(|s| *s != 0)
}
fn path_hash(words: &[u32]) -> u32 {
    let mut h = *words.last().unwrap();
    for byte in words.iter().flat_map(|w| w.to_le_bytes()) {
        h = h.wrapping_add(byte as i8 as u32).wrapping_mul(1025);
        h ^= h >> 6;
    }
    h = h.wrapping_mul(9);
    (h ^ (h >> 11)).wrapping_mul(32769)
}
pub(super) fn active_widget(n: u64, mgr: bool) -> Option<u64> {
    let s = screen(n)?;
    let w = resolve(n, mgr, s)?;
    // A readable cache node is not evidence that its payload still exists.
    if w != 0 {
        let (chain, n) = parents(w)?;
        let top = chain[n - 1];
        if method(top, 0x1b0)? != 0x76bfb0 || field::<u64>(top, 0x1e8)? != s {
            return None;
        }
    }
    Some(w)
}
fn resolve(n: u64, mgr: bool, s: u64) -> Option<u64> {
    let mut path = [0; 256];
    let len = focus_path(n, mgr, &mut path)?;
    if len == 0 || path[0] == 0 {
        return Some(0);
    }
    let key = if len == 1 {
        0
    } else {
        path_hash(&path[1..len])
    };
    if key == 0 {
        return s.checked_add(0x18);
    }
    let buckets = field::<u32>(s, 0x1338)?;
    if buckets > 65536 {
        return None;
    }
    if buckets != 0 {
        let id = (u64::from(path[0]) << 32) | u64::from(key);
        let mut p = field::<u64>(field(s, 0x1330)?, 8 * (id % u64::from(buckets)))?;
        for _ in 0..256 {
            if p == 0 {
                break;
            }
            if field::<u32>(p, 0)? == path[0] && field::<u32>(p, 4)? == key {
                return field(p, 8);
            }
            p = field(p, 16)?;
        }
        if p != 0 {
            return None;
        }
    }
    let n = field::<i32>(s, 0x12e4)?;
    if !(0..=8192).contains(&n) {
        return None;
    }
    let a = field(s, 0x12e8)?;
    let flags = field(s, 0x12f8)?;
    for i in 0..n as u64 {
        if field::<u8>(flags, i)? & 4 != 0 {
            continue;
        }
        let w = field::<u64>(a, i * 8)?;
        if w != 0 && field::<u32>(w, 0x80)? == path[0] && field::<u32>(w, 0x84)? == key {
            return Some(w);
        }
    }
    Some(0)
}
pub(super) fn active_child(n: u64, mgr: bool) -> Option<u64> {
    let w = active_widget(n, mgr)?;
    if w == 0 {
        return Some(0);
    }
    component(w, |c| {
        let vt = field::<u64>(c, 0)?;
        if vt
            == (base()
                + if mgr {
                    super::FOCUS_MGR_COMP_VTABLE
                } else {
                    super::FOCUS_CTRL_VTABLE
                }) as u64
        {
            return Some(true);
        }
        is(c, COMPONENT)?.then_some(false)
    })
}
fn alignment(w: u64, parent: u64, axis: u64, rtl: bool) -> Option<u32> {
    let mut a = field::<u32>(w, 0x60 + axis * 4)?;
    if a > 3 {
        return None;
    }
    if a == 3 && field::<u32>(w, 0x58 + axis * 4)? == 0 {
        a = 1
    }
    if axis == 0 && rtl && a % 2 == 0 {
        a = 2 - a
    }
    if parent != 0 {
        match method(parent, 0x110 + axis * 8)? {
            0x4380 => {}
            0x1546e60 => a = 0,
            slot @ (0x591740 | 0x591790 | 0x2a350e0 | 0x2a35110) => {
                let kind = if matches!(slot, 0x2a350e0 | 0x2a35110) {
                    GRID_DATA
                } else {
                    LAYOUT_DATA
                };
                let d = field(parent, 0xe8)?;
                if d != 0 && is(d, kind)? && field::<u32>(d, 0x1c)? == axis as u32 {
                    a = 0
                }
            }
            0x591830 | 0x591860 => {
                if a == 3
                    || field::<u32>(parent, 0x58 + axis * 4)? != 1
                    || field::<u32>(parent, 0x60 + axis * 4)? != 3
                {
                    a = 0
                }
            }
            _ => return None,
        }
    }
    Some(a)
}
fn scroll_offset(w: u64, k: u64) -> Option<f32> {
    let base_offset = || field(w, 0x3b0 + k);
    let data = field(w, 0xe8)?;
    if data == 0 || !is(data, SCROLL_DATA)? || field::<u8>(data, 0x2c)? == 0 {
        return base_offset();
    }
    let mut p = w;
    for _ in 0..16 {
        match field::<i32>(p, 0x16c)? {
            0 => return base_offset(),
            1..=512 => {}
            _ => return None,
        }
        p = field(field(p, 0x170)?, 0)?;
        if p == 0 {
            return base_offset();
        }
        match method(p, 0xb0)? {
            0x4810 => return base_offset(),
            0x19db300 => return field(p, 0x190 + k),
            0x2a3cd60 => continue,
            _ => return None,
        }
    }
    None
}
pub(super) fn bounds(w: u64) -> Option<[f32; 4]> {
    let (chain, n) = parents(w)?;
    let mut scale = [1.; 2];
    let mut rtl = false;
    let mut origin = [0.; 2];
    let mut size = [0.; 2];
    for i in (0..n).rev() {
        let p = chain[i];
        let parent = chain.get(i + 1).copied().unwrap_or(0);
        match field::<u32>(p, 0x68)? {
            0 => {}
            1 => rtl = false,
            2 => rtl = true,
            _ => return None,
        }
        for axis in 0..2 {
            let k = axis as u64 * 4;
            scale[axis] *= field::<f32>(p, 0x108 + k)?;
            let before = field::<f32>(p, 0x30 + k)?;
            let after = field::<f32>(p, 0x38 + k)?;
            let extent = field::<f32>(p, 0xb0 + k)?;
            let delta = field::<f32>(p, 0xa0 + k)?
                - if field::<u8>(p, 0x155)? != 0 {
                    extent
                } else {
                    field::<f32>(base() as u64, 0x7bc7380 + k)?
                };
            origin[axis] += scale[axis]
                * (field::<f32>(p, 0xa8 + k)?
                    + match alignment(p, parent, axis as u64, rtl)? {
                        0 => before,
                        2 => delta - after,
                        _ => (before - after + delta) * 0.5,
                    });
            if i == 0 {
                size[axis] = scale[axis] * extent
            }
            if i != 0 && is(p, SCROLL)? {
                origin[axis] -= scroll_offset(p, k)?;
            }
        }
    }
    let r = [origin[0], origin[1], size[0], size[1]];
    r.iter().all(|v| v.is_finite()).then_some(r)
}

pub(super) fn top_bounds(w: u64) -> Option<[f32; 4]> {
    let (chain, n) = parents(w)?;
    if !chain[..n].iter().copied().all(super::visible) {
        return None;
    }
    bounds(chain[n - 1])
}
