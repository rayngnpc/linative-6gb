//! Capability discovery is safe before any renderer or title initialization.
#![cfg(feature = "vkx")]

#[test]
fn probe_reports_the_compiled_policy_without_renderer_setup() {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_nativ64-run"))
        .args(["--check", "--build-features"])
        .env("NATIV64_D3D12", "invalid")
        .output()
        .unwrap();
    assert!(out.status.success());
    #[cfg(not(feature = "owner-durables"))]
    assert!(out.stdout.is_empty());
    #[cfg(feature = "owner-durables")]
    assert_eq!(out.stdout, b"owner-durables\n");
}

/// The launcher asks before it offers vkx: one line, nothing initialised, no title.
#[test]
fn the_runner_names_its_engines() {
    for args in [&["--check", "--engines"][..], &["--engines"][..]] {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_nativ64-run"))
            .args(args)
            .env("NATIV64_D3D12", "invalid")
            .output()
            .unwrap();
        assert!(out.status.success(), "{args:?}");
        let want: &[u8] = b"engines: vkx\n";
        assert!(out.stdout.starts_with(want), "{args:?}");
        let capabilities = std::str::from_utf8(&out.stdout[want.len()..]).unwrap();
        assert!(capabilities.lines().any(|line| line.starts_with("vkx dlss-nr: ")));
        assert!(capabilities.lines().all(|line| line.starts_with("vkx ")));
        assert!(
            out.stderr.is_empty(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// NATIV64_D3D12=larp ends a run at once with one line: vkx is the only engine.
#[test]
fn larp_is_refused_with_one_line() {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_nativ64-run"))
        .arg("no-such.exe")
        .env("NATIV64_D3D12", "larp")
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(64));
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(err.lines().count(), 1, "{err}");
    assert!(err.contains("vkx is the only engine"), "{err}");
}

/// LARP_* variables are named (never their values) in one warning line, and not read.
#[test]
fn larp_variables_are_named_and_ignored() {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_nativ64-run"))
        .arg("no-such.exe")
        .env("LARP_UPSCALER", "secret-value")
        .env("LARP_RESOLUTION", "1x1")
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    let line = err.lines().find(|l| l.contains("ignoring")).unwrap_or_else(|| panic!("{err}"));
    assert!(line.contains("LARP_RESOLUTION, LARP_UPSCALER"), "{line}");
    assert!(!err.contains("secret-value"), "{err}");
}
