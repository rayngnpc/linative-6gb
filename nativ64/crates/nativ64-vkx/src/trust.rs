//! The Windows libraries vkx loads itself (DLSS 5 neural rendering, `nvngx_dlssnr.dll`) are
//! mapped only when their SHA-256 is on a short list of known NVIDIA builds. The file is not
//! Authenticode-signed (its security directory is empty), so its hash is what identifies it.
//! Any other file is refused with a log line naming its hash. The import check stays: an import
//! that neither vkx's thunks nor nativ64 provide refuses the load too.
//!
//! The hash is `nativ64::sha256`, the one larp's source check uses.

use std::path::Path;
use std::sync::Mutex;

/// NVIDIA DLSSNR 310.9.16.0 ("NVIDIA DLSSNR - DVS PRODUCTION"), 263.4 MB.
pub const DLSSNR_310_9_16: [u8; 32] =
    hex32("cdfa6c1ec784867182164c7836f324f087b5c9f374d0c9fe46f54999feabf3ed");

/// The same version as NVIDIA ships it, unmodified (254 MB): the copy from a game the user owns,
/// for the public release's drop-in (the release bundles no NVIDIA binary).
pub const DLSSNR_310_9_16_STOCK: [u8; 32] =
    hex32("2bc19bc09a7b89dd44f73e2ac0108fcc586e2154bdd0830f242f4f040e28789f");

/// The known builds: (what it is, SHA-256).
pub const KNOWN: &[(&str, [u8; 32])] = &[
    ("NVIDIA DLSSNR 310.9.16.0", DLSSNR_310_9_16),
    ("NVIDIA DLSSNR 310.9.16.0 (stock)", DLSSNR_310_9_16_STOCK),
];

const fn hex32(s: &str) -> [u8; 32] {
    const fn nib(c: u8) -> u8 {
        match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            _ => panic!("not a lowercase hex digit"),
        }
    }
    let b = s.as_bytes();
    assert!(b.len() == 64);
    let mut out = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        out[i] = nib(b[2 * i]) << 4 | nib(b[2 * i + 1]);
        i += 1;
    }
    out
}

/// Hashes the tests add for their own small DLL (a runner never calls [`allow_for_tests`]).
static TEST_ALLOWED: Mutex<Vec<[u8; 32]>> = Mutex::new(Vec::new());

/// Lets a test map its own DLL through the same path. Not for runs.
#[doc(hidden)]
pub fn allow_for_tests(hash: [u8; 32]) {
    TEST_ALLOWED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(hash);
}

/// SHA-256 of `bytes`.
pub fn sha256(bytes: &[u8]) -> [u8; 32] {
    nativ64::sha256::sha256(bytes)
}

pub fn hex(h: &[u8; 32]) -> String {
    h.iter().map(|b| format!("{b:02x}")).collect()
}

/// Ok when the file's bytes are a known build; Err, logged, otherwise.
pub fn check(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let h = sha256(bytes);
    if let Some((what, _)) = KNOWN.iter().find(|(_, k)| *k == h) {
        eprintln!(
            "nativ64-vkx: {} is {what} (SHA-256 matches)",
            path.display()
        );
        return Ok(());
    }
    if TEST_ALLOWED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&h)
    {
        return Ok(());
    }
    let why = format!(
        "{} refused: SHA-256 {} is not a known NVIDIA build (known: {})",
        path.display(),
        hex(&h),
        KNOWN.iter().map(|(w, _)| *w).collect::<Vec<_>>().join(", ")
    );
    eprintln!("nativ64-vkx: {why}");
    Err(why)
}

/// Where the runner finds `nvngx_dlssnr.dll` with no setting: `lib/dlss-nr/` of the package the
/// runner is in (the runner's folder or one of the four above it, as in the release package's
/// nativ64/target/larp/release/), then `$XDG_DATA_HOME/nativ64/dlss-nr/`
/// (`~/.local/share` without it). The launcher's path setting comes before both.
pub fn dlssnr_candidates(
    exe: Option<&Path>,
    get: impl Fn(&str) -> Option<String>,
) -> Vec<std::path::PathBuf> {
    package_candidates(exe, get, "dlss-nr")
        .into_iter()
        .map(|d| d.join("nvngx_dlssnr.dll"))
        .collect()
}

/// The default folders for `name` (`dlss-nr`, `fsr4`): `lib/<name>/` of the package the
/// runner is in, nearest first, then `$XDG_DATA_HOME/nativ64/<name>/` (`~/.local/share`).
pub fn package_candidates(
    exe: Option<&Path>,
    get: impl Fn(&str) -> Option<String>,
    name: &str,
) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    // The package's root holds lib/; its runner is nativ64/target/larp/release/nativ64-run, four
    // folders down. The runner's folder and the four above it, nearest first.
    if let Some(dir) = exe.and_then(Path::parent) {
        for up in dir.ancestors().take(5) {
            out.push(up.join("lib").join(name));
        }
    }
    let data = get("XDG_DATA_HOME")
        .filter(|v| v.starts_with('/'))
        .map(std::path::PathBuf::from)
        .or_else(|| {
            get("HOME")
                .filter(|h| !h.is_empty())
                .map(|h| Path::new(&h).join(".local/share"))
        });
    if let Some(d) = data {
        out.push(d.join("nativ64").join(name));
    }
    out
}

/// The DLL a run uses: the setting's path, else the first default location holding the file.
pub fn dlssnr_path(
    setting: Option<&Path>,
    exe: Option<&Path>,
    get: impl Fn(&str) -> Option<String>,
) -> Option<std::path::PathBuf> {
    if let Some(p) = setting {
        return Some(p.to_path_buf());
    }
    dlssnr_candidates(exe, get)
        .into_iter()
        .find(|p| p.is_file())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pinned_hash_is_the_supplied_files() {
        assert_eq!(
            hex(&DLSSNR_310_9_16),
            "cdfa6c1ec784867182164c7836f324f087b5c9f374d0c9fe46f54999feabf3ed"
        );
        assert_eq!(
            hex(&DLSSNR_310_9_16_STOCK),
            "2bc19bc09a7b89dd44f73e2ac0108fcc586e2154bdd0830f242f4f040e28789f"
        );
        assert_eq!(
            hex(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn an_unknown_file_is_refused_with_its_hash() {
        let e = check(Path::new("/x/nvngx_dlssnr.dll"), b"MZ not the library").unwrap_err();
        assert!(
            e.contains("refused") && e.contains(&hex(&sha256(b"MZ not the library"))),
            "{e}"
        );
        assert!(e.contains("NVIDIA DLSSNR 310.9.16.0"), "{e}");
    }

    #[test]
    fn the_supplied_file_when_present_passes() {
        // Where a run finds it with no setting ($XDG_DATA_HOME/nativ64/dlss-nr/); read-only, the
        // user's file. Skipped, said, where it is not.
        let env = |k: &str| std::env::var(k).ok();
        let Some(p) = dlssnr_path(None, None, env) else {
            eprintln!(
                "skipped: no nvngx_dlssnr.dll in {:?}",
                dlssnr_candidates(None, env)
            );
            return;
        };
        let bytes = std::fs::read(&p).unwrap();
        check(&p, &bytes).unwrap();
    }

    #[test]
    fn default_locations_in_order() {
        let tmp = std::env::temp_dir().join(format!("n64-nr-{}", std::process::id()));
        let pkg = tmp.join("pkg");
        let data = tmp.join("data");
        let release = pkg.join("nativ64/target/larp/release");
        std::fs::create_dir_all(&release).unwrap();
        let exe = release.join("nativ64-run");
        let env = |k: &str| (k == "XDG_DATA_HOME").then(|| data.to_string_lossy().into_owned());
        let c = dlssnr_candidates(Some(&exe), env);
        assert_eq!(
            c,
            vec![
                release.join("lib/dlss-nr/nvngx_dlssnr.dll"),
                pkg.join("nativ64/target/larp/lib/dlss-nr/nvngx_dlssnr.dll"),
                pkg.join("nativ64/target/lib/dlss-nr/nvngx_dlssnr.dll"),
                pkg.join("nativ64/lib/dlss-nr/nvngx_dlssnr.dll"),
                pkg.join("lib/dlss-nr/nvngx_dlssnr.dll"),
                data.join("nativ64/dlss-nr/nvngx_dlssnr.dll"),
            ]
        );
        assert_eq!(dlssnr_path(None, Some(&exe), env), None, "none there");
        std::fs::create_dir_all(data.join("nativ64/dlss-nr")).unwrap();
        std::fs::write(data.join("nativ64/dlss-nr/nvngx_dlssnr.dll"), b"x").unwrap();
        assert_eq!(dlssnr_path(None, Some(&exe), env), Some(c[5].clone()));
        std::fs::create_dir_all(pkg.join("lib/dlss-nr")).unwrap();
        std::fs::write(pkg.join("lib/dlss-nr/nvngx_dlssnr.dll"), b"x").unwrap();
        assert_eq!(
            dlssnr_path(None, Some(&exe), env),
            Some(c[4].clone()),
            "the package's first"
        );
        let own = Path::new("/games/own/nvngx_dlssnr.dll");
        assert_eq!(
            dlssnr_path(Some(own), Some(&exe), env),
            Some(own.to_path_buf()),
            "the setting wins"
        );
        // Without XDG_DATA_HOME: HOME/.local/share.
        let home = |k: &str| (k == "HOME").then(|| "/home/somebody".to_string());
        assert_eq!(
            dlssnr_candidates(None, home),
            vec![
                Path::new("/home/somebody/.local/share/nativ64/dlss-nr/nvngx_dlssnr.dll")
                    .to_path_buf()
            ]
        );
        std::fs::remove_dir_all(&tmp).unwrap();
    }
}
