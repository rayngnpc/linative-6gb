//! The typed text of the Bookmarks row "Go to coordinates": `x, y [, z [, heading]]`.
//! Commas or spaces separate the numbers. Coordinates are metres, the heading is degrees.

use crate::hle::cheats::Position;
use crate::hle::cheats::script::{COORDINATE_LIMIT, Move};

/// The most characters taken. Four numbers with signs, points and separators fit.
pub(super) const INPUT_LIMIT: usize = 64;
/// One full turn in degrees. A typed heading wraps into one turn.
const FULL_TURN_DEG: f64 = 360.0;
/// The names of the values, in the order of the text. The first two are necessary.
const NAMES: [&str; 4] = ["x", "y", "z", "heading"];
const NECESSARY: usize = 2;

/// Whether `c` can go into the text: a digit, a minus, a point, a comma or a space.
pub(super) fn accepts(c: char) -> bool {
    c.is_ascii_digit() || matches!(c, '-' | '.' | ',' | ' ')
}

/// The move that the text asks for, or a line for the menu that says what is wrong. Without z
/// the move probes the ground, as the waypoint move does.
pub(super) fn parse(text: &str) -> Result<Move, String> {
    let words: Vec<&str> = text.split([',', ' ']).filter(|w| !w.is_empty()).collect();
    if !(NECESSARY..=NAMES.len()).contains(&words.len()) {
        return Err(format!("Type x, y [, z [, heading]]: {NECESSARY} to {} numbers.", NAMES.len()));
    }
    let mut values = Vec::with_capacity(words.len());
    for (word, name) in words.iter().zip(NAMES) {
        let value = word.parse::<f64>().ok().filter(|v| v.is_finite())
            .ok_or_else(|| format!("{name}: {word} is not a number."))?;
        if name != "heading" && value.abs() > COORDINATE_LIMIT {
            return Err(format!("{name}: {value} is outside +-{COORDINATE_LIMIT} m."));
        }
        values.push(value);
    }
    Ok(match values[..] {
        [x, y] => Move::Ground([x, y]),
        [x, y, z] => Move::Typed(Position { xyz: [x, y, z], heading: None }),
        [x, y, z, heading] => Move::Typed(Position {
            xyz: [x, y, z],
            heading: Some((heading.rem_euclid(FULL_TURN_DEG) as f32).to_radians()),
        }),
        _ => unreachable!("the count is checked above"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn typed(text: &str) -> Position {
        match parse(text) {
            Ok(Move::Typed(p)) => p,
            _ => panic!("{text:?} is not a typed place"),
        }
    }

    #[test]
    fn commas_and_spaces_separate_and_z_and_heading_are_optional() {
        assert!(matches!(parse("12.5, -3"), Ok(Move::Ground([x, y])) if x == 12.5 && y == -3.0));
        assert_eq!(typed("1 2 3").xyz, [1.0, 2.0, 3.0]);
        assert_eq!(typed("1,2,3").heading, None);
        assert_eq!(typed(" -1 ,, 2  3 , 90 ").xyz, [-1.0, 2.0, 3.0]);
        let heading = typed("0, 0, 0, 90").heading.unwrap();
        assert!((heading - std::f32::consts::FRAC_PI_2).abs() < 1e-6);
        // A heading wraps into one turn, as in player.teleport.
        let wrapped = typed("0 0 0 -90").heading.unwrap();
        assert!((wrapped.to_degrees() - 270.0).abs() < 1e-3, "{wrapped}");
    }

    #[test]
    fn bad_text_says_what_is_wrong() {
        for (text, why) in [
            ("", "2 to 4 numbers"),
            ("1", "2 to 4 numbers"),
            ("1 2 3 4 5", "2 to 4 numbers"),
            ("1 - 3", "y: - is not a number"),
            ("1 2.3.4", "y: 2.3.4 is not a number"),
            ("1 -2- 3", "y: -2- is not a number"),
            ("1 200000", "outside"),
            ("1 2 -100001", "z: -100001 is outside"),
        ] {
            let got = parse(text).err().unwrap_or_else(|| panic!("{text:?} was taken"));
            assert!(got.contains(why), "{text:?}: {got}");
        }
        assert!(typed("1 2 3 100000.5").heading.is_some(), "the limit is for coordinates only");
    }

    #[test]
    fn only_digits_signs_points_and_separators_are_taken() {
        assert!("0123456789-., ".chars().all(accepts));
        assert!(!"+e_aZ;".chars().any(accepts));
    }
}
