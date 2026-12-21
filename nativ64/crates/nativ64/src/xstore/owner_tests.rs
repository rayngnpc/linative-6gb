use super::*;

#[test]
fn licences_follow_compiled_policy_and_startup_environment() {
    // Never mutate environment or cached policy under concurrent test threads.
    let test = concat!(
        module_path!(),
        "::licences_follow_compiled_policy_and_startup_environment"
    );
    if let Ok(case) = std::env::var("XSTORE_UNIT_CASE") {
        let expected = case == "listed" && cfg!(feature = "owner-durables");
        let s = tests::Store::with_iid(&DURABLES_IID);
        assert_eq!(s.durable_valid(c"SKU2"), expected);
        assert!(!s.durable_valid(c"SKU"));
        return;
    }
    for (case, value) in [
        ("listed", Some("SKU1, SKU2 ,")),
        ("empty", Some("")),
        ("unset", None),
    ] {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child
            .args(["--exact", test.split_once("::").unwrap().1])
            .env("XSTORE_UNIT_CASE", case)
            .env_remove("NATIV64_VKX_OWNED_DURABLES");
        if let Some(value) = value {
            child.env("NATIV64_VKX_OWNED_DURABLES", value);
        }
        let out = child.output().unwrap();
        assert!(
            out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"),
            "{out:?}"
        );
    }
}
