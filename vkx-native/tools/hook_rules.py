#!/usr/bin/env python3
"""Writes the observation rules vkx places (host/app/hooks/rules.inc) from the shared port's patch rule files.

  hook_rules.py PATCH_DIR LOCATED_DIR OUT.inc GROUP... [--own DIR] [--located NAME...]

--own DIR adds vkx's own rules (rules/ in this repo, the same format), every DIR/*.toml after the shared port's, so
the shared rules keep their table indices; each goes under its name's prefix as group.

A GROUP is a file prefix (`graphics` keeps every graphics.*.toml), or LABEL=NAME+NAME... for rules whose files carry
no group prefix: NAME.toml each, kept under the group LABEL (`timing=timer-dt-ms-carry+rope-step-follows-time`).

Our own reader of their data (their tooling never runs): for each `<group>.*.toml` in PATCH_DIR it keeps what binding
and placing need (the module, section, pattern, writes, targets) and the address the rule states for its site (the
first 0x14xxxxxxx of its leading comment, else of its evidence), for the check that the pattern bound where the rule
says. Summaries and evidence text are left out. Located names the targets and stubs use come from LOCATED_DIR the same
way, plus those named after --located (addresses the host binds itself). A `stub` write is kept as its pieces: bytes,
abs64(rva:X), abs64(located:NAME) and resume. Rules whose module is not the executable are skipped and listed."""

import re
import sys
import tomllib
from pathlib import Path

ADDR = re.compile(r"0x(14[0-9a-f]{7})\b")
EXE = {"exe", "title.exe"}


def hexbytes(text: str) -> list[int]:
    out = []
    for tok in text.split():
        out.append(-1 if tok == "??" else int(tok, 16))
    return out


def stated_address(path: Path, doc: dict) -> int:
    for line in path.read_text().splitlines():
        if not line.startswith("#"):
            break
        if m := ADDR.search(line):
            return int(m.group(1), 16) - 0x140000000
    for e in doc.get("evidence", []):
        if m := ADDR.search(e):
            return int(m.group(1), 16) - 0x140000000
    return 0


STUB_TOKEN = re.compile(r"abs64\((rva|located):([^)]+)\)|resume|[0-9a-fA-F]{2}")


def stub_pieces(text: str, used_located: set) -> list[tuple[int, int, str]]:
    """(kind, value, located name): 0 a byte, 1 abs64 of an image RVA, 2 abs64 of a located name, 3 abs64 of the resume
    address (the site's end)."""
    out = []
    for m in STUB_TOKEN.finditer(text):
        tok = m.group(0)
        if tok == "resume":
            out.append((3, 0, ""))
        elif m.group(1) == "rva":
            out.append((1, int(m.group(2), 16), ""))
        elif m.group(1) == "located":
            used_located.add(m.group(2))
            out.append((2, 0, m.group(2)))
        else:
            out.append((0, int(tok, 16), ""))
    if re.sub(STUB_TOKEN, "", text).strip():
        raise SystemExit(f"a stub has a token this reader does not know: {text!r}")
    return out


def c_bytes(values: list[int]) -> str:
    return "{" + ", ".join(str(v) for v in values) + "}"


def c_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def main() -> int:
    patch_dir, located_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    # GROUP... then, after --located, the located names the host binds itself (the addresses no rule names).
    rest = sys.argv[4:]
    extra = rest[rest.index("--located") + 1:] if "--located" in rest else []
    rest = rest[:rest.index("--located")] if "--located" in rest else rest
    own_dir = None
    if "--own" in rest:
        k = rest.index("--own")
        own_dir = Path(rest[k + 1])
        rest = rest[:k] + rest[k + 2:]
    groups = rest
    rules, skipped, used_located = [], [], set(extra)
    batches = []
    for spec in groups:
        g, _, names = spec.partition("=")
        files = [patch_dir / f"{n}.toml" for n in names.split("+")] if names else sorted(patch_dir.glob(f"{g}.*.toml"))
        batches.append((g, files))
    if own_dir is not None:
        for f in sorted(own_dir.glob("*.toml")):
            batches.append((f.stem.partition(".")[0], [f]))
    for g, files in batches:
        for f in files:
            t = tomllib.loads(f.read_text())
            name = t.get("name", f.stem)
            if t.get("module", "exe") not in EXE:
                skipped.append(f"{name}: module {t.get('module')}")
                continue
            writes = t.get("write", [])
            find = t["find"]
            rule = {
                "name": name,
                "group": g,
                "section": find.get("section", ".text"),
                "pattern": hexbytes(find["pattern"]),
                "stated": stated_address(f, t),
                "writes": [],
                "targets": [],
            }
            for w in writes:
                rule["writes"].append({
                    "at": int(w["at"]),
                    "expect": hexbytes(w["expect"]) if "expect" in w else None,
                    "bytes": hexbytes(w["bytes"]) if "bytes" in w else [],
                    "jump": w.get("jump", ""),
                    "caller": w.get("returns") == "caller",
                    "stub": stub_pieces(w["stub"], used_located) if "stub" in w else [],
                })
            for x in t.get("target", []):
                if "located" in x:
                    used_located.add(x["located"])
                    rule["targets"].append({"name": x["name"], "kind": 2, "at": 0, "located": x["located"]})
                elif "decode" in x:
                    rule["targets"].append({"name": x["name"], "kind": 1, "at": int(x["decode"]), "located": ""})
                else:
                    rule["targets"].append({"name": x["name"], "kind": 0, "at": int(x["at"]), "located": ""})
            rules.append(rule)
    located = []
    for n in sorted(used_located):
        f = located_dir / f"{n}.toml"
        t = tomllib.loads(f.read_text())
        located.append({
            "name": n,
            "section": t["find"].get("section", ".text"),
            "pattern": hexbytes(t["find"]["pattern"]),
            "at": int(t.get("decode", t.get("at", 0))),
            "decode": "decode" in t,
        })

    lines = [
        "// Generated by tools/hook_rules.py from the shared port's patch rule files: do not edit. Local only (title",
        "// code bytes). Groups: " + ", ".join(g.partition("=")[0] for g in groups)
        + f". {len(rules)} rules, {len(located)} located names.",
    ]
    if own_dir is not None:
        own = [f.stem for f in sorted(own_dir.glob("*.toml"))]
        lines.append(f"// vkx's own rules (after the shared port's): {', '.join(own) if own else 'none'}.")
    for s in skipped:
        lines.append(f"// skipped: {s}")
    for i, r in enumerate(rules):
        lines.append(f"static const int16_t kPat{i}[] = {c_bytes(r['pattern'])};")
        for j, w in enumerate(r["writes"]):
            expect = w["expect"] if w["expect"] is not None else r["pattern"][w["at"]:w["at"] + max(len(w["bytes"]), 14)]
            if any(b < 0 for b in expect):
                raise SystemExit(f"{r['name']}: write {j} has no fixed expected bytes")
            lines.append(f"static const uint8_t kExp{i}_{j}[] = {c_bytes(expect)};")
            if w["bytes"]:
                lines.append(f"static const uint8_t kBytes{i}_{j}[] = {c_bytes(w['bytes'])};")
            if w["stub"]:
                pieces = ", ".join(f"{{{k}, {hex(v)}, {c_str(n)}}}" for k, v, n in w["stub"])
                lines.append(f"static const HookStubPiece kStub{i}_{j}[] = {{{pieces}}};")
        lines.append(f"static const HookWrite kWrites{i}[] = {{")
        for j, w in enumerate(r["writes"]):
            n_expect = len(w["expect"]) if w["expect"] is not None else max(len(w["bytes"]), 14)
            b = f"kBytes{i}_{j}, {len(w['bytes'])}" if w["bytes"] else "nullptr, 0"
            st = f"kStub{i}_{j}, {len(w['stub'])}" if w["stub"] else "nullptr, 0"
            lines.append(f"    {{{w['at']}, kExp{i}_{j}, {n_expect}, {b}, {c_str(w['jump'])}, {str(w['caller']).lower()}, "
                         f"{st}}},")
        lines.append("};")
        if r["targets"]:
            lines.append(f"static const HookTarget kTargets{i}[] = {{")
            for x in r["targets"]:
                lines.append(f"    {{{c_str(x['name'])}, {x['kind']}, {x['at']}, {c_str(x['located'])}}},")
            lines.append("};")
    for i, l in enumerate(located):
        lines.append(f"static const int16_t kLocPat{i}[] = {c_bytes(l['pattern'])};")
    lines.append("static const HookLocated kLocated[] = {")
    for i, l in enumerate(located):
        lines.append(f"    {{{c_str(l['name'])}, {c_str(l['section'])}, kLocPat{i}, {len(l['pattern'])}, {l['at']}, "
                     f"{str(l['decode']).lower()}}},")
    if not located:
        lines.append('    {"", ".text", nullptr, 0, 0, false},')
    lines.append("};")
    lines.append(f"static constexpr size_t kLocatedCount = {len(located)};")
    lines.append("static const HookRule kRules[] = {")
    for i, r in enumerate(rules):
        t = f"kTargets{i}, {len(r['targets'])}" if r["targets"] else "nullptr, 0"
        lines.append(f"    {{{c_str(r['name'])}, {c_str(r['group'])}, {c_str(r['section'])}, kPat{i}, {len(r['pattern'])}, "
                     f"{hex(r['stated'])}, kWrites{i}, {len(r['writes'])}, {t}}},")
    lines.append("};")
    out.write_text("\n".join(lines) + "\n")
    print(f"{len(rules)} rules, {len(located)} located names, {len(skipped)} skipped", file=sys.stderr)
    for s in skipped:
        print(f"skipped {s}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
