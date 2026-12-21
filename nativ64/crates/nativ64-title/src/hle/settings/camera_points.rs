//! The camera points of scripts: `camera-points.ini` beside the bookmark file, in the file
//! format of the bookmarks ([`super::bookmarks::Book`]). Each line is
//! `id=x,y,z,pitch,roll,heading[,fov]`: the position in metres, the rotation and the field of
//! view in degrees. The Lua functions `camera.save_point`, `camera.points` and
//! `camera.remove_point` call these functions on the title thread.

use std::io::{self, Write};
use std::path::PathBuf;

use super::bookmarks::{Book, Record, finite};

/// The file of the camera points, in the folder of the bookmark file.
const FILE: &str = "camera-points.ini";
/// The field of view that the title's camera takes, in degrees (SET_CAM_FOV).
const FOV_MIN: f64 = 1.0;
const FOV_MAX: f64 = 130.0;

/// A saved camera point: position in metres, rotation (pitch, roll, heading) and field of view
/// in degrees.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CameraPoint {
    pub at: [f64; 3],
    pub rot: [f64; 3],
    pub fov: Option<f64>,
}

impl Record for CameraPoint {
    fn read(fields: &[&str]) -> Option<Self> {
        let [x, y, z, p, r, h, rest @ ..] = fields else { return None };
        let fov = match rest {
            [] => None,
            [f] => Some(finite(f).filter(|f| (FOV_MIN..=FOV_MAX).contains(f))?),
            _ => return None,
        };
        Some(CameraPoint { at: [finite(x)?, finite(y)?, finite(z)?], rot: [finite(p)?, finite(r)?, finite(h)?], fov })
    }
    fn write(&self, out: &mut Vec<u8>) -> io::Result<()> {
        let ([x, y, z], [p, r, h]) = (self.at, self.rot);
        write!(out, "{x:e},{y:e},{z:e},{p:e},{r:e},{h:e}")?;
        if let Some(f) = self.fov {
            write!(out, ",{f:e}")?;
        }
        Ok(())
    }
    fn valid(&self) -> bool {
        self.at.iter().chain(&self.rot).all(|n| n.is_finite())
            && self.fov.is_none_or(|f| (FOV_MIN..=FOV_MAX).contains(&f))
    }
}

fn path() -> PathBuf {
    super::book_file().with_file_name(FILE)
}

fn load() -> Result<Book<CameraPoint>, String> {
    Book::load(&path()).map_err(|e| format!("{FILE} not read: {e}"))
}

/// The saved points, in the order of the file.
pub(crate) fn points() -> Result<Vec<(u64, CameraPoint)>, String> {
    load().map(|book| book.entries)
}

/// Appends `point` to the file. Returns its number.
pub(crate) fn save(point: CameraPoint) -> Result<u64, String> {
    load()?.add(&path(), point).map_err(|e| format!("{FILE} not written: {e}"))
}

/// Removes the point with the number `id` from the file.
pub(crate) fn remove(id: u64) -> Result<(), String> {
    load()?.delete(&path(), id).map_err(|e| format!("{FILE} not written: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn points_round_trip_and_a_broken_file_stays_as_it_is() {
        let dir = std::env::temp_dir().join(format!("camera-points-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join(FILE);
        let mut book = Book::<CameraPoint>::load(&file).unwrap();
        let a = CameraPoint { at: [1.5, -2.0, 30.0], rot: [-10.0, 0.0, 270.5], fov: Some(45.0) };
        let b = CameraPoint { fov: None, ..a };
        assert_eq!((book.add(&file, a).unwrap(), book.add(&file, b).unwrap()), (1, 2));
        assert_eq!(Book::<CameraPoint>::load(&file).unwrap().entries, [(1, a), (2, b)]);
        book.delete(&file, 1).unwrap();
        assert_eq!(Book::<CameraPoint>::load(&file).unwrap().entries, [(2, b)]);
        assert!(book.add(&file, CameraPoint { fov: Some(FOV_MAX + 1.0), ..a }).is_err());
        for broken in ["next=3\n2=1,2,3\n", "next=3\n2=1,2,3,4,5,6,0.5\n", "next=3\n2=1,2,3,4,5,NaN\n", "next=3\n2=1,2,3,4,5,6,7,8\n"] {
            std::fs::write(&file, broken).unwrap();
            assert!(Book::<CameraPoint>::load(&file).is_err(), "{broken:?}");
            assert_eq!(std::fs::read_to_string(&file).unwrap(), broken);
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}
