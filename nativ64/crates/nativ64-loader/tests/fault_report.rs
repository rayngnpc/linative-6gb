//! The fatal report of nativ64-run's fault handler. Each case runs in a child process (the
//! report ends it with status 139) and checks the lines after the first: the access kind and
//! address, the thread, the registers with the memory they point at, the stack and the code
//! around `rip`.

use nativ64_loader::{Image, LoadOptions};

const IMAGE_BASE: u64 = 0x1_4300_0000;
const TEXT_RVA: usize = 0x1000;
const TEXT_RAW: usize = 0x200;
const TEXT_RAW_SIZE: usize = 0x200;

fn put(b: &mut [u8], o: usize, v: &[u8]) {
    b[o..o + v.len()].copy_from_slice(v);
}

/// A PE32+ whose entry point is `code` (tests/exec.rs's layout, no relocations needed).
fn pe(code: &[u8]) -> Vec<u8> {
    let mut f = vec![0u8; TEXT_RAW + TEXT_RAW_SIZE];
    f[..2].copy_from_slice(b"MZ");
    put(&mut f, 0x3c, &0x80u32.to_le_bytes());
    let nt = 0x80;
    put(&mut f, nt, b"PE\0\0");
    let fh = nt + 4;
    put(&mut f, fh, &0x8664u16.to_le_bytes());
    put(&mut f, fh + 2, &1u16.to_le_bytes());
    put(&mut f, fh + 16, &240u16.to_le_bytes());
    put(&mut f, fh + 18, &0x22u16.to_le_bytes());
    let opt = fh + 20;
    put(&mut f, opt, &0x20bu16.to_le_bytes());
    put(&mut f, opt + 16, &(TEXT_RVA as u32).to_le_bytes());
    put(&mut f, opt + 24, &IMAGE_BASE.to_le_bytes());
    put(&mut f, opt + 32, &0x1000u32.to_le_bytes());
    put(&mut f, opt + 36, &0x200u32.to_le_bytes());
    put(&mut f, opt + 56, &0x2000u32.to_le_bytes());
    put(&mut f, opt + 60, &0x200u32.to_le_bytes());
    put(&mut f, opt + 108, &16u32.to_le_bytes());
    let sh = opt + 240;
    put(&mut f, sh, b".text");
    put(&mut f, sh + 8, &0x1000u32.to_le_bytes());
    put(&mut f, sh + 12, &(TEXT_RVA as u32).to_le_bytes());
    put(&mut f, sh + 16, &(TEXT_RAW_SIZE as u32).to_le_bytes());
    put(&mut f, sh + 20, &(TEXT_RAW as u32).to_le_bytes());
    put(&mut f, sh + 36, &0xE000_0020u32.to_le_bytes());
    put(&mut f, TEXT_RAW, code);
    f
}

/// `mov rcx, IMAGE_BASE; mov rbx, 0x1122334455667788; mov r14, IMAGE_BASE+0x80;
/// mov rax, rax_value; mov edx, [rax+0x18]; ret`: the faulting load is at `image+0x1028`, as in
/// the title crash this report was made for.
fn faulting_code(rax_value: u64) -> Vec<u8> {
    let mut c = vec![0x48, 0xB9];
    c.extend_from_slice(&IMAGE_BASE.to_le_bytes());
    c.extend_from_slice(&[0x48, 0xBB]);
    c.extend_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
    c.extend_from_slice(&[0x49, 0xBE]);
    c.extend_from_slice(&(IMAGE_BASE + 0x80).to_le_bytes());
    c.extend_from_slice(&[0x48, 0xB8]);
    c.extend_from_slice(&rax_value.to_le_bytes());
    c.extend_from_slice(&[0x8B, 0x50, 0x18, 0xC3]);
    c
}

/// What the parent runs in each child: load, install the handlers as nativ64-run does, fault.
fn child(mode: &str) {
    let rax = match mode {
        "noncanonical" => 0xdead_0000_0000_0000,
        _ => 0x10,
    };
    let img = Image::load(&pe(&faulting_code(rax)), &LoadOptions::default()).unwrap();
    nativ64_loader::fault::install(img.base(), img.size());
    nativ64_loader::fault::setup_thread();
    if mode == "host" {
        unsafe { (0x10 as *mut u8).write_volatile(1) };
    }
    img.run_main().unwrap();
    std::process::exit(0);
}

/// Runs a child; returns its status and stderr.
fn run_child(mode: &str, env: &[(&str, &str)]) -> (i32, String) {
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "fatal_report", "--nocapture", "--test-threads=1"])
        .env("FAULT_CHILD", mode)
        .env_remove("NATIV64_FAULT_DETAILS")
        .env_remove("NATIV64_NO_SEH")
        .envs(env.iter().copied())
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stderr).into_owned();
    if let Ok(dir) = std::env::var("FAULT_REPORT_SAMPLE_DIR") {
        let tag = if env.is_empty() { "" } else { "-opt-out" };
        std::fs::write(format!("{dir}/{mode}{tag}.txt"), &text).unwrap();
    }
    (out.status.code().unwrap_or(-1), text)
}

fn line<'a>(text: &'a str, prefix: &str) -> &'a str {
    text.lines()
        .find(|l| l.starts_with(prefix))
        .unwrap_or_else(|| panic!("no line starting {prefix:?} in\n{text}"))
}

#[test]
fn fatal_report() {
    if let Ok(mode) = std::env::var("FAULT_CHILD") {
        child(&mode);
    }
    let b = IMAGE_BASE;

    // A guest read through a bad pointer nobody handles: nativ64's SEH dispatch reports it.
    let (code, text) = run_child("guest", &[]);
    assert_eq!(code, 139, "guest: {text}");
    let lines: Vec<&str> = text.lines().collect();
    let first = lines
        .iter()
        .position(|l| l.starts_with("nativ64: backtrace"))
        .unwrap_or_else(|| panic!("no backtrace line: {text}"));
    // The two first lines keep their shape, now with the real address.
    assert_eq!(
        lines[first + 1],
        format!(
            "nativ64: fatal exception 0xc0000005 at address 0x28, rip {:#x} (image+0x1028)",
            b + 0x1028
        )
    );
    assert_eq!(
        lines[first + 2],
        "nativ64: access violation: read of 0x28 (unreadable), signal 11 code 1 page-fault error 0x4"
    );
    let tid = line(&text, "nativ64: thread ");
    // run_main runs the entry point on its own thread.
    assert!(tid.ends_with(" \"nativ64-main\""), "{tid}");
    assert_eq!(
        line(&text, "nativ64: rax "),
        "nativ64: rax 0x0000000000000010"
    );
    assert_eq!(
        line(&text, "nativ64: rbx "),
        "nativ64: rbx 0x1122334455667788"
    );
    // A register into readable memory: its 64 bytes (the image's headers: "MZ", e_lfanew).
    assert_eq!(
        line(&text, "nativ64: rcx "),
        format!(
            "nativ64: rcx {b:#018x} (image+0x0) [0000000000005a4d 0000000000000000 \
             0000000000000000 0000000000000000 0000000000000000 0000000000000000 \
             0000000000000000 0000008000000000]"
        )
    );
    assert!(
        line(&text, "nativ64: r14 ").starts_with(&format!(
            "nativ64: r14 {:#018x} (image+0x80) [0001866400004550 ",
            b + 0x80
        )),
        "{text}"
    );
    assert!(line(&text, "nativ64: rsp ").contains(" ["), "{text}");
    assert_eq!(
        line(&text, "nativ64: rip "),
        format!("nativ64: rip {:#018x} (image+0x1028)", b + 0x1028)
    );
    assert!(line(&text, "nativ64: rflags 0x").len() > 17);
    assert!(line(&text, "nativ64: stack rsp+0xc0 ").contains(" ["));
    // 32 bytes before rip (the end of `mov rax, 0x10`) and from rip on.
    let code_line = line(&text, "nativ64: code rip-0x20 ");
    assert!(
        code_line.contains(" 48 b8 10 00 00 00 00 00 00 00 | 8b 50 18 c3 00"),
        "{code_line}"
    );
    assert!(text.lines().count() - first < 40, "bounded: {text}");

    // A non-canonical pointer: a #GP, which carries no address.
    let (code, text) = run_child("noncanonical", &[]);
    assert_eq!(code, 139, "noncanonical: {text}");
    assert!(
        line(&text, "nativ64: access violation: ").contains("general protection"),
        "{text}"
    );
    assert_eq!(
        line(&text, "nativ64: rax "),
        "nativ64: rax 0xdead000000000000"
    );

    // A fault in host code: the signal report gets the same details.
    let (code, text) = run_child("host", &[]);
    assert_eq!(code, 139, "host: {text}");
    assert!(line(&text, "nativ64: fatal SIGSEGV (11) at address 0x10, rip ").len() > 0);
    assert!(
        line(&text, "nativ64: access violation: ")
            .starts_with("nativ64: access violation: write of 0x10 (unreadable), signal 11 code 1"),
        "{text}"
    );
    assert!(line(&text, "nativ64: rip 0x").len() > 20);
    line(&text, "nativ64: r15 ");

    // Opt-out: the first lines only.
    let (code, text) = run_child("guest", &[("NATIV64_FAULT_DETAILS", "0")]);
    assert_eq!(code, 139, "quiet: {text}");
    line(&text, "nativ64: fatal exception 0xc0000005 at address 0x28");
    assert!(!text.contains("nativ64: rax"), "quiet: {text}");
}
