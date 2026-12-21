"""The card policy: every default, limit and note that depends on the graphics card, read from
card_policy.txt. The runner carries the same file (nativ64-vkx card_policy.rs); keep the two
readers in step (tests/test_card_policy.py checks both against the file's [examples])."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

FILE = Path(__file__).with_name("card_policy.txt")
KINDS = ("fixed", "default", "only", "note", "engine")
VENDORS = ("nvidia", "amd", "intel")
GEFORCE_SERIES = (30, 40, 50)  # what geforce_series() can answer


@dataclass(frozen=True)
class Rule:
    id: str
    vendor: str
    kind: str
    geforce: tuple[int, ...] = ()
    radeon: tuple[int, ...] = ()
    settings: dict[str, tuple[str, ...]] = field(default_factory=dict)  # VAR -> values ("*": any but off)
    switches: tuple[str, ...] = ()
    elsewhere: str = ""  # "off", "unset" or "" (nothing)
    when: tuple[str, str] | None = None
    min_vram_mib: int = 0
    why: str = ""
    evidence: str = ""

    def matches(self, vendor: str | None, model: str) -> bool:
        if (vendor or vendor_of(model)) != self.vendor:
            return False
        if self.geforce and geforce_series(model) not in self.geforce:
            return False
        return not self.radeon or radeon_series(model) in self.radeon

    def names(self, var: str) -> bool:
        """The rule's switches include `var` (a trailing * is a prefix)."""
        return any(var.startswith(s[:-1]) if s.endswith("*") else var == s for s in self.switches)


def parse(text: str) -> tuple[list[dict[str, str]], dict[str, str]]:
    """Sections of `key = value` (continuation lines indented) in file order, and [examples]."""
    sections: list[dict[str, str]] = []
    examples: dict[str, str] = {}
    current: dict[str, str] | None = None
    key = ""
    for raw in text.splitlines():
        if not raw.strip() or raw.lstrip().startswith(("#", ";")):
            continue
        if raw[0] in " \t":
            if current is None or not key:
                raise ValueError(f"card policy: continuation line without a key: {raw.strip()}")
            current[key] = (current[key] + "\n" + raw.strip()).strip()
            continue
        line = raw.strip()
        if line.startswith("[") and line.endswith("]"):
            name = line[1:-1].strip()
            current = examples if name == "examples" else {"id": name}
            if name != "examples":
                sections.append(current)
            key = ""
            continue
        if current is None or "=" not in line:
            raise ValueError(f"card policy: not a key = value line: {line}")
        key, value = (part.strip() for part in line.split("=", 1))
        current[key] = value
    return sections, examples


def _rule(d: dict[str, str]) -> Rule:
    kind = d.get("kind", "")
    if kind not in KINDS or d.get("vendor") not in VENDORS:
        raise ValueError(f"card policy: rule {d['id']} needs a vendor and a kind")
    settings = {}
    for line in d.get("settings", "").splitlines():
        var, _, values = line.partition("=")
        settings[var.strip()] = tuple(values.split())
    when = None
    if "when" in d:
        var, _, value = d["when"].partition("=")
        when = (var.strip(), value.strip())
    return Rule(d["id"], d["vendor"], kind, tuple(int(x) for x in d.get("geforce", "").split()),
                tuple(int(x) for x in d.get("radeon", "").split()), settings, tuple(d.get("switches", "").split()),
                d.get("elsewhere", ""), when, int(d.get("min_vram_mib", "0")), d.get("why", ""),
                d.get("evidence", ""))


@cache
def rules() -> tuple[Rule, ...]:
    return tuple(_rule(d) for d in parse(FILE.read_text(encoding="utf-8"))[0])


@cache
def examples() -> dict[str, int | None]:
    return {k: None if v == "none" else int(v) for k, v in parse(FILE.read_text(encoding="utf-8"))[1].items()}


def rule(rule_id: str) -> Rule:
    return next(r for r in rules() if r.id == rule_id)


def geforce_series(name: str) -> int | None:
    """30, 40 or 50 for a concrete GeForce RTX model; None for the vendor alone, a workstation RTX
    4000/5000."""
    match = re.fullmatch(r"(?:NVIDIA )?(?:GeForce )?RTX (30|40|50)([1-9])0(?:D|Ti)?(?: .*)?", name.strip())
    if not match or (match[1] != "50" and int(match[2]) < 5):
        return None
    return int(match[1])


def radeon_series(name: str) -> int | None:
    """The generation of a Radeon RX model with four digits: 9 for an RX 9070."""
    match = re.search(r"RX ([1-9])\d\d\d", name)
    return int(match[1]) if match else None


def vendor_of(name: str) -> str | None:
    if re.search(r"NVIDIA|GeForce|RTX", name):
        return "nvidia"
    if re.search(r"AMD|Radeon|\bRX\b", name):
        return "amd"
    if re.search(r"Intel|\bArc\b", name):
        return "intel"
    return None


def rules_for(vendor: str | None, model: str, kind: str | None = None) -> list[Rule]:
    """The rules for a card (`vendor` None: from the model's name), in file order."""
    return [r for r in rules() if (kind is None or r.kind == kind) and r.matches(vendor, model)]


def offers(vendor: str | None, model: str, var: str, value: str = "*") -> bool:
    """Whether the card is offered `var=value`: True unless an "only" rule names it and none of
    those rules matches the card. `value` "*" asks about the switch as a whole (a rule's
    `switches`); a value, about that value (a rule's `settings`, "*" there: any value but off)."""
    named = []
    for r in rules():
        if r.kind != "only":
            continue
        if r.names(var):
            named.append(r)
        elif value != "*" and var in r.settings and (
                value in r.settings[var] or ("*" in r.settings[var] and value not in ("", "off"))):
            named.append(r)
    return not named or any(r.matches(vendor, model) for r in named)


def offered_values(vendor: str | None, model: str, var: str) -> tuple[str, ...]:
    """The values "only" rules offer this card for `var`, in file order, without repeats."""
    out: list[str] = []
    for r in rules_for(vendor, model, "only"):
        out += [v for v in r.settings.get(var, ()) if v not in out]
    return tuple(out)


def withheld(vendor: str | None, model: str, elsewhere: str) -> tuple[str, ...]:
    """The switches of "only" rules this card does not match whose other cards get `elsewhere`."""
    out: list[str] = []
    for r in rules():
        if r.kind == "only" and r.elsewhere == elsewhere and not r.matches(vendor, model):
            out += [s for s in r.switches if s not in out]
    return tuple(out)


def fixed(vendor: str | None, model: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for r in rules_for(vendor, model, "fixed"):
        for var, values in r.settings.items():
            out.setdefault(var, values[0])
    return out


def auto_default(vendor: str | None, model: str, var: str, vram_mib: int = 0,
                 picked: dict[str, str] | None = None) -> str | None:
    """Auto's value for `var` on this card: the first matching default rule that sets it."""
    for r in rules_for(vendor, model, "default"):
        if var not in r.settings or (r.min_vram_mib and vram_mib < r.min_vram_mib):
            continue
        if r.when and (picked or {}).get(r.when[0]) != r.when[1]:
            continue
        return r.settings[var][0]
    return None


def notes(vendor: str | None, model: str) -> list[str]:
    return [r.why for r in rules_for(vendor, model, "note")]


def dlss_fg_modes(name: str) -> tuple[str, ...]:
    """DLSS frame generation's values for a GeForce model, "off" first."""
    return ("off", *offered_values("nvidia", name, "NATIV64_VKX_DLSS_FG")) if geforce_series(name) else ("off",)


def why(vendor: str | None, model: str, var: str) -> str:
    """The reason of the first rule for this card that sets or offers `var`."""
    for r in rules_for(vendor, model):
        if var in r.settings or r.names(var):
            return r.why
    return ""
