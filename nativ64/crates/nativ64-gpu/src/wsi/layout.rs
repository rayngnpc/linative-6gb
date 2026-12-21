use nativ64::gameinput::menumouse as ui;

/// Largest centered rectangle with the source aspect ratio in a nonempty window.
pub(crate) fn aspect_fit(sw: u32, sh: u32, width: u32, height: u32) -> (u32, u32, u32, u32) {
    let scaled_w = u64::from(height) * u64::from(sw);
    let scaled_h = u64::from(width) * u64::from(sh);
    let (w, h) = if scaled_w < scaled_h {
        ((scaled_w / u64::from(sh)).max(1) as u32, height)
    } else {
        (width, (scaled_h / u64::from(sw)).max(1) as u32)
    };
    ((width - w) / 2, (height - h) / 2, w, h)
}

pub(super) type ShownFit = ((i32, i32), Option<(u32, u32, u32, u32)>);
pub(super) fn remember_fit(
    shown: &mut Option<ShownFit>,
    new: ShownFit,
    revoke: impl FnOnce(),
) -> bool {
    if *shown == Some(new) {
        return false;
    }
    if shown.replace(new).is_some() {
        revoke();
    }
    true
}

pub(super) fn fitted(
    xy: [f64; 2],
    fit: (u32, u32, u32, u32),
    output: (u32, u32),
) -> Option<ui::Position> {
    let (x, y, w, h) = fit;
    let norm = [(xy[0] - x as f64) / w as f64, (xy[1] - y as f64) / h as f64];
    norm.iter()
        .all(|n| (0.0..1.0).contains(n))
        .then(|| ui::Position {
            client: xy,
            norm,
            output: [output.0, output.1],
        })
}

/// The X content child reports its own pixels; Wayland already reports parent pixels.
/// Both then use the same outer fit and the mailbox's half-open stage transform.
pub(super) fn child_position(
    local: [f64; 2],
    fit: (u32, u32, u32, u32),
    output: (u32, u32),
) -> Option<ui::Position> {
    fitted(
        [local[0] + f64::from(fit.0), local[1] + f64::from(fit.1)],
        fit,
        output,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn child_pixel_passes_through_outer_fit_and_inner_stage_once() {
        for (w, h, left, right) in [
            (1920, 1080, 0, 1920),
            (3440, 1440, 440, 3000),
            (5120, 1440, 1280, 3840),
            (2560, 1080, 320, 2240),
        ] {
            for extra in [0, 101] {
                let fit = aspect_fit(w, h, w + extra, h);
                let stage = |x| {
                    let p = child_position([x, 0.], fit, (w, h))?;
                    assert_eq!(p.client[0], x + f64::from(extra / 2));
                    ui::stage(p.norm, p.output, [0., 0., 16., 9.])
                };
                assert!(stage(left as f64 - 0.125).is_none());
                assert!(stage(left as f64).is_some());
                assert!(stage(right as f64 - 0.125).is_some());
                assert!(stage(right as f64).is_none());
            }
        }
    }
}
