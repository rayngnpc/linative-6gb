//! The inventory has no image, renderer or display prerequisite.
#![cfg(feature = "vkx")]
#[test]
fn inventory_before_renderer_validation() {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_nativ64-run"))
        .arg("--list-pads")
        .env("NATIV64_PAD", "off")
        .env("NATIV64_D3D12", "invalid")
        .output()
        .unwrap();
    assert!(out.status.success());
    let rows = String::from_utf8(out.stdout).unwrap();
    assert!(rows.contains("chosen=no") || rows.contains("No input devices found"));
    assert!(!rows.contains("chosen=yes"));
}

#[test]
fn inventory_flag_does_not_intercept_save_converter_arguments() {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_nativ64-run"))
        .args(["--check", "--convert-larp-saves", "--list-pads"])
        .env("NATIV64_PAD", "off")
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("save conversion: expected TITLEID"));
}
