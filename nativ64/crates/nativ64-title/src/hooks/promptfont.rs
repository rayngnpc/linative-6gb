//! Glyph outlines from a TrueType font, for the key caps' labels and the PlayStation
//! shoulders' lettering. larp read them from Segoe UI through GDI; here the font is
//! `NATIV64_VKX_PROMPT_FONT=<file>` if set, then DejaVu Sans Bold built into the runner
//! (printable ASCII, the four arrows, Enter and Backspace: every label character). The host's
//! own fonts are not looked up: distributions keep them in different folders, and a player
//! with none of the expected paths kept the stock pictures. A character is taken from the
//! first font that has it. Fonts with TrueType outlines (`glyf`) only; a font that does not
//! read is skipped.
//!
//! What is read: `head` (units per em, `loca`'s format), `cmap` (formats 4 and 12 of the
//! Unicode subtables), `hhea` and `hmtx` (advances), `loca` and `glyf` (simple glyphs, and
//! composite ones placed by offset and scale). Outer contours are clockwise with y up, as
//! TrueType has them and as larp's [`Glyph`] takes them.

use crate::formats::gfx::{Contour, Edge};
use crate::tables::prompts::{EmPoint, Glyph};

/// DejaVu Sans Bold cut to the label characters (`assets/fonts`, licence beside it).
const BUILT_IN: &[u8] = include_bytes!("../../assets/fonts/DejaVuSans-Bold-prompts.ttf");
/// The built-in font's name in the log.
const BUILT_IN_NAME: &str = "DejaVu Sans Bold (built in)";
/// The largest font file read.
const LARGEST_FONT_BYTES: u64 = 64 << 20;
/// How deep composite glyphs may nest.
const DEEPEST_COMPOSITE: u32 = 4;

/// The fonts the labels are drawn with.
pub struct Fonts {
    faces: Vec<Ttf>,
}

fn read_face(path: &std::path::Path) -> Option<Ttf> {
    use std::{io::Read, os::unix::fs::OpenOptionsExt};
    let file = std::fs::OpenOptions::new().read(true).custom_flags(libc::O_NONBLOCK).open(path).ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() || meta.len() > LARGEST_FONT_BYTES {
        return None;
    }
    let mut bytes = Vec::new();
    file.take(LARGEST_FONT_BYTES + 1).read_to_end(&mut bytes).ok()?;
    if bytes.len() as u64 > LARGEST_FONT_BYTES {
        return None;
    }
    Ttf::parse(bytes)
}

impl Fonts {
    /// The fonts found (none is not an error: then no label is drawn and the icons keep their
    /// pictures).
    pub fn open() -> Fonts {
        let own = std::env::var("NATIV64_VKX_PROMPT_FONT").ok().filter(|p| !p.trim().is_empty());
        let mut faces = Vec::new();
        let mut names = Vec::new();
        for path in own.iter() {
            let Ok(canonical) = std::fs::canonicalize(path) else {
                title_log!("prompts: NATIV64_VKX_PROMPT_FONT names no file, skipped");
                continue;
            };
            // The file name only: a font the player names may sit under their home folder.
            let name = canonical.file_name().map_or_else(|| "a font".into(), |name| name.to_string_lossy().into_owned());
            match read_face(&canonical) {
                Some(face) => {
                    faces.push(face);
                    names.push(name);
                }
                None => title_log!("prompts: {name} is not a TrueType font this reader takes, skipped"),
            }
        }
        match Ttf::parse(BUILT_IN.to_vec()) {
            Some(face) => {
                faces.push(face);
                names.push(BUILT_IN_NAME.into());
            }
            None => title_log!("prompts: the built-in font does not read"),
        }
        title_log!("prompts: label fonts {}", names.join(", "));
        Fonts { faces }
    }

    /// The character's outline from the first font that has it.
    pub fn glyph(&self, character: char) -> Option<Glyph> {
        self.faces.iter().find_map(|face| face.glyph(character))
    }
}

fn u16_at(d: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_be_bytes(d.get(at..at + 2)?.try_into().ok()?))
}
fn i16_at(d: &[u8], at: usize) -> Option<i16> {
    u16_at(d, at).map(|v| v as i16)
}
fn u32_at(d: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(d.get(at..at + 4)?.try_into().ok()?))
}

/// A TrueType font in memory, its tables found.
pub struct Ttf {
    data: Vec<u8>,
    units_per_em: f64,
    long_loca: bool,
    glyphs: u16,
    loca: std::ops::Range<usize>,
    glyf: std::ops::Range<usize>,
    hmtx: std::ops::Range<usize>,
    long_metrics: u16,
    /// The Unicode subtable: its offset in `data` and its format (4 or 12).
    cmap: (usize, u16),
}

impl Ttf {
    /// `None` for anything but a TrueType font with the tables listed in the module's notes.
    pub fn parse(data: Vec<u8>) -> Option<Ttf> {
        let version = u32_at(&data, 0)?;
        if version != 0x0001_0000 && version != u32::from_be_bytes(*b"true") {
            return None;
        }
        let tables = u16_at(&data, 4)?;
        let table = |name: &[u8; 4]| -> Option<std::ops::Range<usize>> {
            (0..usize::from(tables)).find_map(|i| {
                let at = 12 + 16 * i;
                if data.get(at..at + 4)? != name {
                    return None;
                }
                let (offset, len) = (u32_at(&data, at + 8)? as usize, u32_at(&data, at + 12)? as usize);
                (offset.checked_add(len)? <= data.len()).then_some(offset..offset + len)
            })
        };
        let (head, maxp, hhea) = (table(b"head")?, table(b"maxp")?, table(b"hhea")?);
        let units_per_em = u16_at(&data, head.start + 18)?;
        let long_loca = i16_at(&data, head.start + 50)? == 1;
        let glyphs = u16_at(&data, maxp.start + 4)?;
        let long_metrics = u16_at(&data, hhea.start + 34)?;
        let cmap = table(b"cmap")?;
        let subtables = u16_at(&data, cmap.start + 2)?;
        let mut best: Option<(u8, usize, u16)> = None;
        for i in 0..usize::from(subtables) {
            let at = cmap.start + 4 + 8 * i;
            let (platform, encoding) = (u16_at(&data, at)?, u16_at(&data, at + 2)?);
            let offset = cmap.start + u32_at(&data, at + 4)? as usize;
            let format = u16_at(&data, offset)?;
            // full Unicode first, then the basic plane
            let rank = match (platform, encoding, format) {
                (3, 10, 12) | (0, 4 | 6, 12) => 2,
                (3, 1, 4) | (0, 0..=3, 4) => 1,
                _ => continue,
            };
            if best.is_none_or(|b| rank > b.0) {
                best = Some((rank, offset, format));
            }
        }
        let (_, offset, format) = best?;
        let ttf = Ttf {
            units_per_em: f64::from(units_per_em.max(1)),
            long_loca,
            glyphs,
            loca: table(b"loca")?,
            glyf: table(b"glyf")?,
            hmtx: table(b"hmtx")?,
            long_metrics: long_metrics.max(1),
            cmap: (offset, format),
            data,
        };
        Some(ttf)
    }

    /// The glyph index of `c`; `None` (or 0, the missing glyph) when the font lacks it.
    pub fn index(&self, c: char) -> Option<u16> {
        let d = &self.data;
        let c = u32::from(c);
        let (at, format) = self.cmap;
        let found = match format {
            4 => {
                let c = u16::try_from(c).ok()?;
                let segments = usize::from(u16_at(d, at + 6)? / 2);
                let ends = at + 14;
                let starts = ends + 2 * segments + 2;
                let deltas = starts + 2 * segments;
                let ranges = deltas + 2 * segments;
                let s = (0..segments).find(|&s| u16_at(d, ends + 2 * s).is_some_and(|end| end >= c))?;
                let start = u16_at(d, starts + 2 * s)?;
                if c < start {
                    return None;
                }
                let delta = u16_at(d, deltas + 2 * s)?;
                let range = u16_at(d, ranges + 2 * s)?;
                if range == 0 {
                    c.wrapping_add(delta)
                } else {
                    let at = ranges + 2 * s + usize::from(range) + 2 * usize::from(c - start);
                    let g = u16_at(d, at)?;
                    if g == 0 { 0 } else { g.wrapping_add(delta) }
                }
            }
            12 => {
                let groups = u32_at(d, at + 12)? as usize;
                if groups > (d.len().checked_sub(at + 16)? / 12).min(1_114_112) {
                    return None;
                }
                (0..groups).find_map(|g| {
                    let at = at + 16 + 12 * g;
                    let (first, last, glyph) = (u32_at(d, at)?, u32_at(d, at + 4)?, u32_at(d, at + 8)?);
                    (first..=last).contains(&c).then(|| u16::try_from(glyph.checked_add(c - first)?).ok()).flatten()
                })?
            }
            _ => return None,
        };
        (found != 0 && found < self.glyphs).then_some(found)
    }

    /// The pen's advance after glyph `g`, in font units.
    fn advance(&self, g: u16) -> Option<u16> {
        let i = usize::from(g.min(self.long_metrics - 1));
        u16_at(&self.data, self.hmtx.start + 4 * i)
    }

    /// The bytes of glyph `g` in `glyf` (empty for a glyph with no outline).
    fn glyph_bytes(&self, g: u16) -> Option<&[u8]> {
        let d = &self.data;
        let i = usize::from(g);
        let (start, end) = if self.long_loca {
            (u32_at(d, self.loca.start + 4 * i)? as usize, u32_at(d, self.loca.start + 4 * i + 4)? as usize)
        } else {
            (2 * usize::from(u16_at(d, self.loca.start + 2 * i)?), 2 * usize::from(u16_at(d, self.loca.start + 2 * i + 2)?))
        };
        if start > end || self.glyf.start + end > self.glyf.end {
            return None;
        }
        d.get(self.glyf.start + start..self.glyf.start + end)
    }

    /// The outline of glyph `g` in font units, y up, each point with whether it is on the curve.
    fn points(&self, g: u16, depth: u32, budget: &mut usize) -> Option<Vec<Vec<([f64; 2], bool)>>> {
        *budget = budget.checked_sub(1)?;
        let b = self.glyph_bytes(g)?;
        if b.is_empty() {
            return Some(Vec::new());
        }
        let contours = i16_at(b, 0)?;
        if contours >= 0 {
            let points = simple(b, contours as usize)?;
            *budget = budget.checked_sub(points.iter().map(Vec::len).sum())?;
            return Some(points);
        }
        if depth >= DEEPEST_COMPOSITE {
            return None;
        }
        // a composite: its components, each moved (and scaled) into place
        let mut out = Vec::new();
        let mut at = 10;
        loop {
            let flags = u16_at(b, at)?;
            let part = u16_at(b, at + 2)?;
            at += 4;
            let (dx, dy) = if flags & 0x1 != 0 {
                let v = (i16_at(b, at)?, i16_at(b, at + 2)?);
                at += 4;
                (f64::from(v.0), f64::from(v.1))
            } else {
                let v = (*b.get(at)? as i8, *b.get(at + 1)? as i8);
                at += 2;
                (f64::from(v.0), f64::from(v.1))
            };
            if flags & 0x2 == 0 {
                // placed by matching points: not read
                return None;
            }
            let f2dot14 = |at: usize| i16_at(b, at).map(|v| f64::from(v) / 16384.0);
            let [mut a, mut bb, mut c, mut d] = [1.0, 0.0, 0.0, 1.0];
            if flags & 0x8 != 0 {
                a = f2dot14(at)?;
                d = a;
                at += 2;
            } else if flags & 0x40 != 0 {
                (a, d) = (f2dot14(at)?, f2dot14(at + 2)?);
                at += 4;
            } else if flags & 0x80 != 0 {
                (a, bb, c, d) = (f2dot14(at)?, f2dot14(at + 2)?, f2dot14(at + 4)?, f2dot14(at + 6)?);
                at += 8;
            }
            for contour in self.points(part, depth + 1, budget)? {
                out.push(contour.into_iter().map(|([x, y], on)| ([a * x + c * y + dx, bb * x + d * y + dy], on)).collect());
            }
            if flags & 0x20 == 0 {
                break;
            }
        }
        Some(out)
    }

    /// The glyph of `c`, in ems; `None` when the font lacks it.
    pub fn glyph(&self, c: char) -> Option<Glyph> {
        let g = self.index(c)?;
        let em = self.units_per_em;
        let contours = self
            .points(g, 0, &mut 65_536)?
            .into_iter()
            .filter(|p| p.len() >= 2)
            .map(|p| contour(&p.into_iter().map(|([x, y], on)| ([x / em, y / em], on)).collect::<Vec<_>>()))
            .collect();
        if Vec::is_empty(&contours) {
            return None;
        }
        Some(Glyph { contours, advance_ems: f64::from(self.advance(g)?) / em })
    }
}

/// The points of a simple glyph with `n` contours.
fn simple(b: &[u8], n: usize) -> Option<Vec<Vec<([f64; 2], bool)>>> {
    let mut ends = Vec::with_capacity(n);
    for i in 0..n {
        ends.push(usize::from(u16_at(b, 10 + 2 * i)?));
    }
    let count = ends.last().map_or(0, |e| e + 1);
    if ends.windows(2).any(|w| w[1] < w[0]) {
        return None;
    }
    let mut at = 10 + 2 * n;
    let instructions = usize::from(u16_at(b, at)?);
    at += 2 + instructions;
    let mut flags = Vec::with_capacity(count);
    while flags.len() < count {
        let f = *b.get(at)?;
        at += 1;
        flags.push(f);
        if f & 0x8 != 0 {
            let repeat = *b.get(at)?;
            at += 1;
            for _ in 0..repeat {
                flags.push(f);
            }
        }
    }
    flags.truncate(count);
    let mut coordinate = |short: u8, same: u8| -> Option<Vec<f64>> {
        let mut v = 0i32;
        let mut out = Vec::with_capacity(count);
        for &f in &flags {
            if f & short != 0 {
                let d = i32::from(*b.get(at)?);
                at += 1;
                v += if f & same != 0 { d } else { -d };
            } else if f & same == 0 {
                v += i32::from(i16_at(b, at)?);
                at += 2;
            }
            out.push(f64::from(v));
        }
        Some(out)
    };
    let xs = coordinate(0x2, 0x10)?;
    let ys = coordinate(0x4, 0x20)?;
    let mut out = Vec::with_capacity(n);
    let mut first = 0;
    for &end in &ends {
        out.push((first..=end).map(|i| ([xs[i], ys[i]], flags[i] & 1 != 0)).collect());
        first = end + 1;
    }
    Some(out)
}

/// A closed contour of quadratic edges from TrueType points (two off-curve points in a row
/// have an on-curve point between them).
fn contour(points: &[([f64; 2], bool)]) -> Contour<EmPoint> {
    let mid = |a: [f64; 2], b: [f64; 2]| [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
    let n = points.len();
    // start on the curve: the first on-curve point, else between the first two
    let first_on = points.iter().position(|p| p.1);
    let (start, order): (EmPoint, Vec<usize>) = match first_on {
        Some(i) => (points[i].0, (1..=n).map(|k| (i + k) % n).collect()),
        None => (mid(points[n - 1].0, points[0].0), (0..n).collect()),
    };
    let mut edges = Vec::new();
    let mut control: Option<EmPoint> = None;
    for i in order {
        let (p, on) = points[i];
        match (on, control) {
            (true, None) => edges.push(Edge::Line(p)),
            (true, Some(c)) => {
                edges.push(Edge::Curve { control: c, to: p });
                control = None;
            }
            (false, None) => control = Some(p),
            (false, Some(c)) => {
                edges.push(Edge::Curve { control: c, to: mid(c, p) });
                control = Some(p);
            }
        }
    }
    if let Some(c) = control {
        edges.push(Edge::Curve { control: c, to: start });
    }
    // closed at its start (the last on-curve point is the start itself)
    if edges.last().map(|e| e.points()[1]) != Some(start) {
        edges.push(Edge::Line(start));
    }
    Contour { start, edges }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn be16(v: &mut Vec<u8>, x: u16) {
        v.extend(x.to_be_bytes());
    }

    /// A font of three glyphs (missing, a square for 'A' with an off-curve corner, and a
    /// composite 'B' of 'A' moved right), units per em 1000.
    fn tiny_font() -> Vec<u8> {
        let mut glyf = Vec::new();
        // glyph 1: one contour, 4 points: (0,0) on, (0,700) on, (500,700) off, (500,0) on
        let g1 = {
            let mut g = Vec::new();
            for v in [1u16, 0, 0, 500, 700, 3, 0] {
                be16(&mut g, v); // contours, bounds, end point 3, no instructions
            }
            g.extend([0x1, 0x1, 0x0, 0x1]); // on, on, off, on
            for x in [0i16, 0, 500, 0] {
                g.extend(x.to_be_bytes()); // x deltas: 0, 0, +500, 0
            }
            for y in [0i16, 700, 0, -700] {
                g.extend(y.to_be_bytes());
            }
            g
        };
        // glyph 2: composite of glyph 1 at (600, 0), word offsets, xy values
        let g2 = {
            let mut g = Vec::new();
            for v in [0xffffu16, 0, 0, 1100, 700, 0x0003, 1, 600, 0] {
                be16(&mut g, v);
            }
            g
        };
        let mut loca = vec![0u32];
        glyf.extend(&g1);
        glyf.resize(glyf.len().next_multiple_of(4), 0);
        loca.push(0); // glyph 0 empty
        let one_end = glyf.len() as u32;
        glyf.extend(&g2);
        loca = vec![0, 0, one_end, glyf.len() as u32];
        let mut head = vec![0u8; 54];
        head[18..20].copy_from_slice(&1000u16.to_be_bytes());
        head[50..52].copy_from_slice(&1i16.to_be_bytes());
        let mut maxp = vec![0u8; 6];
        maxp[4..6].copy_from_slice(&3u16.to_be_bytes());
        let mut hhea = vec![0u8; 36];
        hhea[34..36].copy_from_slice(&3u16.to_be_bytes());
        let mut hmtx = Vec::new();
        for adv in [500u16, 600, 1200] {
            be16(&mut hmtx, adv);
            be16(&mut hmtx, 0);
        }
        let loca_bytes: Vec<u8> = loca.iter().flat_map(|v| v.to_be_bytes()).collect();
        // cmap: one subtable (3, 1) format 4 with 'A' (65) -> 1, 'B' -> 2, and the end segment
        let mut sub = Vec::new();
        for v in [4u16, 0, 0, 4, 4, 1, 0] {
            be16(&mut sub, v); // format, length, language, segX2, search range, selector, shift
        }
        for v in [66u16, 0xffff, 0, 65, 0xffff] {
            be16(&mut sub, v); // ends, pad, starts
        }
        for v in [(1i16 - 65) as u16, 1, 0, 0] {
            be16(&mut sub, v); // deltas, range offsets
        }
        let mut cmap = Vec::new();
        for v in [0u16, 1, 3, 1] {
            be16(&mut cmap, v);
        }
        cmap.extend(12u32.to_be_bytes());
        cmap.extend(sub);
        let tables: Vec<(&[u8; 4], Vec<u8>)> = vec![
            (b"cmap", cmap),
            (b"glyf", glyf),
            (b"head", head),
            (b"hhea", hhea),
            (b"hmtx", hmtx),
            (b"loca", loca_bytes),
            (b"maxp", maxp),
        ];
        let mut font = Vec::new();
        font.extend(0x0001_0000u32.to_be_bytes());
        be16(&mut font, tables.len() as u16);
        font.extend([0; 6]);
        let mut offset = 12 + 16 * tables.len();
        let mut bodies = Vec::new();
        for (name, body) in &tables {
            font.extend(*name);
            font.extend([0; 4]);
            font.extend((offset as u32).to_be_bytes());
            font.extend((body.len() as u32).to_be_bytes());
            bodies.extend(body);
            bodies.resize(bodies.len().next_multiple_of(4), 0);
            offset = 12 + 16 * tables.len() + bodies.len();
        }
        font.extend(bodies);
        font
    }

    #[test]
    fn a_simple_glyph_reads_as_lines_and_a_curve() {
        let f = Ttf::parse(tiny_font()).unwrap();
        assert_eq!(f.index('A'), Some(1));
        assert_eq!(f.index('C'), None);
        let g = f.glyph('A').unwrap();
        assert_eq!(g.advance_ems, 0.6);
        assert_eq!(g.contours.len(), 1);
        let c = &g.contours[0];
        assert_eq!(c.start, [0.0, 0.0]);
        assert_eq!(c.edges, vec![Edge::Line([0.0, 0.7]), Edge::Curve { control: [0.5, 0.7], to: [0.5, 0.0] }, Edge::Line([0.0, 0.0])]);
    }

    #[test]
    fn a_composite_is_its_parts_moved() {
        let f = Ttf::parse(tiny_font()).unwrap();
        let g = f.glyph('B').unwrap();
        assert_eq!(g.advance_ems, 1.2);
        assert_eq!(g.contours[0].start, [0.6, 0.0]);
        assert_eq!(g.contours[0].edges[0], Edge::Line([0.6, 0.7]));
    }

    #[test]
    fn off_curve_runs_get_points_between_them() {
        let p = |x: f64, y: f64, on| ([x, y], on);
        let c = contour(&[p(0.0, 0.0, false), p(1.0, 0.0, false), p(1.0, 1.0, true)]);
        assert_eq!(c.start, [1.0, 1.0]);
        assert_eq!(c.edges, vec![Edge::Curve { control: [0.0, 0.0], to: [0.5, 0.0] }, Edge::Curve { control: [1.0, 0.0], to: [1.0, 1.0] }]);
        // no point on the curve at all: starts between the last and the first
        let c = contour(&[p(0.0, 0.0, false), p(2.0, 0.0, false)]);
        assert_eq!(c.start, [1.0, 0.0]);
        assert_eq!(c.edges.last().unwrap().points()[1], [1.0, 0.0]);
    }

    #[test]
    fn missing_and_oversized_font_files_are_skipped() {
        let path = std::env::temp_dir().join(format!("n64-font-limit-{}", std::process::id()));
        assert!(read_face(&path).is_none());
        let f = std::fs::OpenOptions::new().create_new(true).write(true).open(&path).unwrap();
        f.set_len(LARGEST_FONT_BYTES + 1).unwrap();
        assert!(read_face(&path).is_none());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn what_is_not_a_truetype_font_is_refused() {
        assert!(Ttf::parse(b"OTTO\0\0\0\0".to_vec()).is_none());
        assert!(Ttf::parse(Vec::new()).is_none());
        let mut cut = tiny_font();
        cut.truncate(200);
        assert!(Ttf::parse(cut).is_none());
    }

    /// The built-in font alone gives every label character, each within reach of its advance,
    /// whatever fonts the machine has.
    #[test]
    fn the_built_in_font_outlines_every_label_character() {
        let fonts = Fonts { faces: vec![Ttf::parse(BUILT_IN.to_vec()).expect("the built-in font reads")] };
        for character in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abceilmnprstaS\u{2190}\u{2191}\u{2192}\u{2193}\u{21B5}\u{232B}".chars() {
            let glyph = fonts.glyph(character).unwrap_or_else(|| panic!("{character}"));
            assert!(!glyph.contours.is_empty() && glyph.advance_ems > 0.1, "{character}");
            for contour in &glyph.contours {
                for [x, y] in contour.points() {
                    assert!((-0.5..1.6).contains(&x) && (-0.5..1.3).contains(&y), "{character}: {x} {y}");
                }
            }
        }
    }
}
