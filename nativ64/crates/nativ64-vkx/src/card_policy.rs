//! The card policy: every default, limit and note that depends on the graphics card, from the
//! launcher's `card_policy.txt` (compiled in). The launcher reads the same file (card_policy.py);
//! both readers are tested against its `[examples]`. The runner applies the `fixed` rules and the
//! `default` rules it owns (settings.rs), and logs each one it applied.

/// The policy file, as the launcher ships it.
pub const TEXT: &str = include_str!("../../../launcher/nativ64_launcher/card_policy.txt");

/// One rule (a section of the file).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Rule {
    pub id: String,
    pub vendor: String,
    pub kind: String,
    pub geforce: Vec<u8>,
    pub radeon: Vec<u8>,
    /// `VAR` and its values ("*": any value but off), in file order.
    pub settings: Vec<(String, Vec<String>)>,
    pub switches: Vec<String>,
    pub elsewhere: String,
    pub why: String,
}

impl Rule {
    pub fn matches(&self, name: &str) -> bool {
        if vendor_of(name) != Some(self.vendor.as_str()) {
            return false;
        }
        (self.geforce.is_empty() || geforce_series(name).is_some_and(|s| self.geforce.contains(&s)))
            && (self.radeon.is_empty() || radeon_series(name).is_some_and(|s| self.radeon.contains(&s)))
    }

    fn value(&self, var: &str) -> Option<&[String]> {
        self.settings.iter().find(|(v, _)| v == var).map(|(_, vals)| vals.as_slice())
    }
}

/// Sections of `key = value` lines (indented lines continue a value) in file order, and the
/// `[examples]` pairs.
pub fn parse(text: &str) -> Result<(Vec<Vec<(String, String)>>, Vec<(String, String)>), String> {
    let (mut sections, mut examples) = (Vec::<Vec<(String, String)>>::new(), Vec::new());
    let mut in_examples = false;
    let mut started = false;
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        if raw.starts_with([' ', '\t']) {
            let last = if in_examples { examples.last_mut() } else { sections.last_mut().and_then(|s| s.last_mut()) };
            match last.filter(|_| started) {
                Some(last) => last.1 = format!("{}\n{line}", last.1).trim().to_string(),
                None => return Err(format!("continuation line without a key: {line}")),
            }
            continue;
        }
        if let Some(name) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
            in_examples = name.trim() == "examples";
            if !in_examples {
                sections.push(vec![("id".into(), name.trim().into())]);
            }
            started = false;
            continue;
        }
        let (key, value) = line.split_once('=').ok_or_else(|| format!("not a key = value line: {line}"))?;
        let pair = (key.trim().to_string(), value.trim().to_string());
        match sections.last_mut() {
            _ if in_examples => examples.push(pair),
            Some(section) => section.push(pair),
            None => return Err(format!("not in a section: {line}")),
        }
        started = true;
    }
    Ok((sections, examples))
}

fn rule(section: &[(String, String)]) -> Rule {
    let get = |k: &str| section.iter().find(|(key, _)| key == k).map_or("", |(_, v)| v.as_str());
    let numbers = |k: &str| get(k).split_whitespace().filter_map(|n| n.parse().ok()).collect();
    Rule {
        id: get("id").into(),
        vendor: get("vendor").into(),
        kind: get("kind").into(),
        geforce: numbers("geforce"),
        radeon: numbers("radeon"),
        settings: get("settings")
            .lines()
            .filter_map(|l| l.split_once('='))
            .map(|(var, vals)| (var.trim().into(), vals.split_whitespace().map(String::from).collect()))
            .collect(),
        switches: get("switches").split_whitespace().map(String::from).collect(),
        elsewhere: get("elsewhere").into(),
        why: get("why").into(),
    }
}

/// Every rule, in file order.
pub fn rules() -> &'static [Rule] {
    static RULES: std::sync::OnceLock<Vec<Rule>> = std::sync::OnceLock::new();
    RULES.get_or_init(|| match parse(TEXT) {
        Ok((sections, _)) => sections.iter().map(|s| rule(s)).collect(),
        Err(why) => panic!("card_policy.txt: {why}"),
    })
}

/// The file's `[examples]`: a GPU name and its GeForce series (None: "none").
pub fn examples() -> Vec<(String, Option<u8>)> {
    parse(TEXT).map(|(_, e)| e).unwrap_or_default().into_iter().map(|(k, v)| (k, v.parse().ok())).collect()
}

/// 30, 40 or 50 for a concrete GeForce RTX model (a workstation RTX 4000/5000 or the
/// vendor alone: None). vkx selects a device by a substring of its name, so require the model.
pub fn geforce_series(name: &str) -> Option<u8> {
    let name = name.trim();
    let name = name.strip_prefix("NVIDIA ").unwrap_or(name);
    let name = name.strip_prefix("GeForce ").unwrap_or(name);
    let model = name.strip_prefix("RTX ")?.split(' ').next()?;
    let model = model.strip_suffix('D').or_else(|| model.strip_suffix("Ti")).unwrap_or(model);
    match model.as_bytes() {
        [b'3' | b'4', b'0', b'5'..=b'9', b'0'] | [b'5', b'0', b'1'..=b'9', b'0'] => Some((model.as_bytes()[0] - b'0') * 10),
        _ => None,
    }
}

/// The generation of a four-digit Radeon RX model: 9 for an RX 9070.
pub fn radeon_series(name: &str) -> Option<u8> {
    let at = name.find("RX ")? + 3;
    let digits = name.get(at..at + 4)?.as_bytes();
    (digits.iter().all(u8::is_ascii_digit) && digits[0] != b'0').then(|| digits[0] - b'0')
}

pub fn vendor_of(name: &str) -> Option<&'static str> {
    let word = |w: &str| name.split(|c: char| !c.is_ascii_alphanumeric()).any(|x| x == w);
    if name.contains("NVIDIA") || name.contains("GeForce") || name.contains("RTX") {
        Some("nvidia")
    } else if name.contains("AMD") || name.contains("Radeon") || word("RX") {
        Some("amd")
    } else if name.contains("Intel") || word("Arc") {
        Some("intel")
    } else {
        None
    }
}

/// The rules for a device name, in file order.
pub fn rules_for(name: &str) -> impl Iterator<Item = &'static Rule> + '_ {
    rules().iter().filter(move |r| r.matches(name))
}

/// A `fixed` rule's value for `var` on this card, with the rule.
pub fn fixed(name: &str, var: &str) -> Option<(&'static str, &'static Rule)> {
    rules_for(name).filter(|r| r.kind == "fixed").find_map(|r| r.value(var).and_then(|v| v.first()).map(|v| (v.as_str(), r)))
}

/// Auto's value for `var` on this card (the first `default` rule that sets it, without a `when` or
/// memory condition: those are the launcher's), with the rule.
pub fn auto_default(name: &str, var: &str) -> Option<(&'static str, &'static Rule)> {
    rules_for(name).filter(|r| r.kind == "default").find_map(|r| r.value(var).and_then(|v| v.first()).map(|v| (v.as_str(), r)))
}

/// Whether the card is offered `var=value`: true unless an `only` rule names the value and none of
/// them matches the card ("*" in a rule: any value but off).
pub fn offers(name: &str, var: &str, value: &str) -> bool {
    let mut named = rules().iter().filter(|r| r.kind == "only").filter(|r| {
        r.value(var).is_some_and(|vals| vals.iter().any(|v| v == value || (v == "*" && !matches!(value, "" | "off"))))
    });
    let mut any = false;
    let offered = named.any(|r| {
        any = true;
        r.matches(name)
    });
    offered || !any
}

/// The log line of a rule the runner applied.
pub fn line(rule: &Rule, var: &str, value: &str) -> String {
    format!("card policy: {} {var}={value} ({}): {}", rule.id, rule.kind, rule.why)
}

/// `--check --card-policy NAME`: every rule for the card, one line each.
pub fn report(name: &str) -> Vec<String> {
    let mut out = vec![format!(
        "card: {name} (vendor {}, GeForce series {}, Radeon RX {})",
        vendor_of(name).unwrap_or("unknown"),
        geforce_series(name).map_or("none".into(), |s| s.to_string()),
        radeon_series(name).map_or("none".into(), |s| format!("{s}000"))
    )];
    let mut defaults: Vec<&str> = Vec::new();
    for r in rules_for(name) {
        // A default whose every variable an earlier default already sets is not used.
        let shadowed = r.kind == "default" && !r.settings.is_empty() && r.settings.iter().all(|(v, _)| defaults.contains(&v.as_str()));
        if r.kind == "default" {
            defaults.extend(r.settings.iter().map(|(v, _)| v.as_str()));
        }
        let mut what: Vec<String> = r.settings.iter().map(|(v, vals)| format!("{v}={}", vals.join("|"))).collect();
        what.extend(r.switches.iter().cloned());
        let what = if what.is_empty() { String::new() } else { format!(" {}", what.join(" ")) };
        let kind = if shadowed { format!("{}, not used: an earlier rule sets it", r.kind) } else { r.kind.clone() };
        out.push(format!("{} ({kind}){what}: {}", r.id, r.why));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_file_parses_and_every_rule_has_a_vendor_kind_and_reason() {
        assert!(rules().len() >= 10);
        for r in rules() {
            assert!(["nvidia", "amd", "intel"].contains(&r.vendor.as_str()), "{}", r.id);
            assert!(["fixed", "default", "only", "note", "engine"].contains(&r.kind.as_str()), "{}", r.id);
            assert!(!r.why.is_empty(), "{}", r.id);
        }
    }

    #[test]
    fn the_parser_reads_continuations_and_refuses_bad_lines() {
        let (s, e) = parse("[a]\nswitches =\n    X\n    Y\nwhy = a = b\n[examples]\nRTX 5090 = 50\n").unwrap();
        assert_eq!(s, vec![vec![("id".into(), "a".into()), ("switches".into(), "X\nY".into()), ("why".into(), "a = b".into())]]);
        assert_eq!(e, vec![("RTX 5090".into(), "50".into())]);
        assert!(parse("vendor = nvidia\n").is_err());
        assert!(parse("[a]\nno delimiter\n").is_err());
        assert!(parse("[a]\n    orphan\n").is_err());
    }

    #[test]
    fn geforce_series_matches_the_files_examples() {
        let examples = examples();
        assert!(examples.len() >= 8);
        for (name, series) in examples {
            assert_eq!(geforce_series(&name), series, "{name}");
        }
        assert_eq!(radeon_series("AMD Radeon RX 9070 XT"), Some(9));
        assert_eq!(radeon_series("Radeon 780M"), None);
    }

    #[test]
    fn queries_per_card() {
        assert_eq!(fixed("NVIDIA GeForce RTX 3060", "NATIV64_VKX_PROVEN_PATHS").map(|f| f.0), Some("on"));
        assert_eq!(fixed("RTX 5090", "NATIV64_VKX_PROVEN_PATHS"), None);
        assert_eq!(fixed("RTX 4000 Ada Generation", "NATIV64_VKX_PROVEN_PATHS"), None);
        assert_eq!(auto_default("RTX 4070", "NATIV64_VKX_HDR").map(|f| f.0), Some("off"));
        assert_eq!(auto_default("AMD Radeon RX 9070 XT", "NATIV64_VKX_HDR"), None);
        assert!(offers("RTX 5090", "NATIV64_VKX_SHADERS", "/x"));
        assert!(!offers("RTX 4090", "NATIV64_VKX_SHADERS", "/x"));
        assert!(!offers("AMD Radeon RX 9070 XT", "NATIV64_VKX_SHADERS", "/x"));
        assert!(offers("RTX 4090", "NATIV64_VKX_SHADERS", "off"));
        let amd = report("AMD Radeon RX 9070 XT");
        assert!(amd.iter().any(|l| l.starts_with("upscaler-radeon (default, not used: an earlier rule sets it)")), "{amd:?}");
        let r = report("NVIDIA GeForce RTX 3060");
        assert!(r.iter().any(|l| l.starts_with("rtx30-40-safe-vulkan-paths (fixed) NATIV64_VKX_PROVEN_PATHS=on: ")), "{r:?}");
    }

    #[test]
    fn a_run_records_the_rules_it_applied() {
        let run = |gpu: &str, hdr: &str| {
            let vars = [("NATIV64_GPU", gpu.to_string()), ("NATIV64_VKX_HDR", hdr.to_string())];
            crate::settings::from_env(|k| vars.iter().find(|(n, _)| *n == k).map(|(_, v)| v.clone()).filter(|v| !v.is_empty()))
        };
        let lines = run("NVIDIA GeForce RTX 3060", "").card_policy;
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert!(lines[0].starts_with("card policy: rtx30-40-safe-vulkan-paths NATIV64_VKX_PROVEN_PATHS=on (fixed): Always on"));
        assert!(lines[1].starts_with("card policy: rtx30-40-hdr-sdr NATIV64_VKX_HDR=off (default): "));
        assert_eq!(run("NVIDIA GeForce RTX 3060", "on").card_policy.len(), 1); // the player's HDR choice wins
        assert!(run("NVIDIA GeForce RTX 5090", "").card_policy.is_empty());
        assert!(run("AMD Radeon RX 9070 XT", "").card_policy.is_empty());
    }
}
