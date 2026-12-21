#!/usr/bin/env python3
"""Builds a shader override pack (HLSL sources and manifests) into the loose files the renderer's override loader
reads (gfx/shader_overrides.cpp): <hash>.spv and <hash>.desc, and for batched entries <hash>.batched.spv,
<hash>.batched.desc and <hash>.batched.meta.

Written for this tree. It reads the same manifest format as the shared port's override builder (whose script is never
run here) and calls the same tools with the same arguments: dxc for HLSL, glslangValidator then spirv-opt for GLSL,
then spirv-val for Vulkan 1.4 with scalar block layout. It leaves out the shared builder's compile cache, its pack
writer, its llvmpipe variant and its ABI cross-check against the corpus.

  build_overrides.py PACK_DIR --out OUT [-j N] [--dxc PATH] [--stock-descs DIR] [--report TSV] [--parse-only]
                     [--only HASHES]

PACK_DIR is given at run time and only read. OUT must not lie inside a git work tree. --stock-descs names a folder of
<hash>.desc files (vkx_census --desc-dir) used for entries whose `desc` file the pack does not hold. --parse-only reads
the manifests and resolves every entry without running any tool."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import tomllib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

SUFFIX_STAGE = {".hlsl": "cs", ".glsl": "cs", ".comp": "cs", ".frag": "ps", ".vert": "vs", ".mesh": "ms",
                ".task": "as", ".geom": "gs"}
STAGES = {"cs": ("cs_6_6", "comp"), "ps": ("ps_6_6", "frag"), "vs": ("vs_6_6", "vert"), "es": ("vs_6_6", "vert"),
          "ms": ("ms_6_6", "mesh"), "as": ("as_6_6", "task"), "ts": ("as_6_6", "task"), "gs": ("gs_6_6", "geom")}
DEFINE_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(=.*)?")
HASH_RE = re.compile(r"[0-9a-f]{16}")
QUEUE_COUNTS_OFF, QUEUE_ROWS_OFF, RESOLVE_CONSTANTS_OFF = 0x0E0, 0x120, 0x320
STOCK_ABI = "abi native-v1"


class ManifestError(Exception):
    pass


def fnv1a64(text: str) -> int:
    h = 14695981039346656037
    for b in text.encode("utf-8"):
        h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h or 1


def queue_offset(value: object, key: str, ctx: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value & 31 or value <= 0 or (value >> 5) > 255:
        raise ManifestError(f"{ctx}: {key!r} must be a multiple of 32 with 0 < (off >> 5) <= 255")
    return value


def pack_queue_flags(base: int, compact: bool, qc: int, qr: int, rc: int) -> int:
    if not compact:
        return base
    slot = lambda off, default: 0 if off == default else off >> 5  # noqa: E731
    return ((base & 0xFE) | 1 | (slot(qc, QUEUE_COUNTS_OFF) << 8) | (slot(qr, QUEUE_ROWS_OFF) << 16)
            | (slot(rc, RESOLVE_CONSTANTS_OFF) << 24))


def u32(value: object, key: str, ctx: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= 0xFFFFFFFF:
        raise ManifestError(f"{ctx}: {key!r} must be a uint32")
    return value


def str_list(value: object, key: str, ctx: str, pattern: re.Pattern | None = None) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) and v and (pattern is None or pattern.fullmatch(v))
                                              for v in value):
        raise ManifestError(f"{ctx}: {key!r} must be a list of {'NAME or NAME=VALUE' if pattern else 'non-empty'} strings")
    return tuple(value)


def with_stock_abi(text: str) -> str:
    """A stock translation's description as an override's: the `abi native-v1` line after the key line."""
    if STOCK_ABI in text.splitlines():
        return text
    first, _, rest = text.partition("\n")
    return f"{first}\n{STOCK_ABI}\n{rest}"


@dataclass(frozen=True)
class Compile:
    """One compiler invocation; entries share it when every input is equal."""
    source: Path
    stage: str
    entry: str
    include_dirs: tuple[Path, ...]
    defines: tuple[str, ...]

    @property
    def profile(self) -> str:
        return STAGES[self.stage][0]


@dataclass
class Entry:
    hash: str
    family: str
    stage: str
    base: Compile
    desc_text: str | None
    desc_from: str  # file, inline, bundle, fallback, stock, none
    batched: Compile | None = None
    batched_desc_text: str | None = None
    batched_meta: str | None = None  # "<family id hex16> <variant> <flags>"
    problems: list[str] = field(default_factory=list)


def read_bundle(path: Path) -> dict[str, str]:
    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
    elif path.suffix.lower() == ".toml":
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    else:
        raise ManifestError(f"{path}: descs_file must be .json or .toml")
    if isinstance(raw, dict) and isinstance(raw.get("descs"), dict):
        raw = raw["descs"]
    if not isinstance(raw, dict):
        raise ManifestError(f"{path}: expected an object mapping key to description text")
    return {str(k).lower(): str(v) for k, v in raw.items()}


def include_dirs(source: Path, manifest_dir: Path, extra: list[Path], pack: Path) -> tuple[Path, ...]:
    out: list[Path] = []
    for d in [source.parent, manifest_dir, *extra, pack]:
        if d not in out:
            out.append(d)
    return tuple(out)


def parse_manifest(manifest: Path, pack: Path, stock_descs: Path | None) -> list[Entry]:
    """Every entry of one manifest, resolved. Raises ManifestError for a malformed manifest (the whole family)."""
    doc = tomllib.loads(manifest.read_text(encoding="utf-8"))
    mdir = manifest.parent.resolve()
    family = manifest.parent.name
    bundle: dict[str, str] = {}
    if doc.get("descs_file"):
        bp = mdir / str(doc["descs_file"])
        if not bp.is_file():
            raise ManifestError(f"{manifest}: missing descs_file {bp.name}")
        bundle = read_bundle(bp)

    # A family's `desc` file that the pack lacks is the stock description of the entry naming the same file.
    rows = doc.get("overrides", [])
    hash_of_desc = {str(r["desc"]): str(r.get("hash", "")).lower() for r in reversed(rows)
                    if isinstance(r, dict) and r.get("desc")}
    families: dict[str, dict] = {}
    raw_families = doc.get("batched_families", {})
    if not isinstance(raw_families, dict):
        raise ManifestError(f"{manifest}: 'batched_families' must be a table")
    for name, f in raw_families.items():
        ctx = f"{manifest}: batched_families.{name}"
        if not isinstance(f, dict) or not f.get("source"):
            raise ManifestError(f"{ctx}: missing 'source'")
        desc_text = f.get("desc_text")
        if desc_text is not None and not isinstance(desc_text, str):
            raise ManifestError(f"{ctx}: 'desc_text' must be a string")
        family_problem = None
        if f.get("desc"):
            dp = mdir / str(f["desc"])
            stock = (stock_descs / f"{hash_of_desc.get(str(f['desc']), '')}.desc") if stock_descs else None
            if dp.is_file():
                desc_text = dp.read_text(encoding="utf-8")
            elif stock is not None and stock.is_file():
                desc_text = with_stock_abi(stock.read_text(encoding="utf-8"))
            else:
                desc_text, family_problem = None, f"missing batched family desc {dp.name}"
        compact = f.get("queue_counts_compact", False)
        if not isinstance(compact, bool):
            raise ManifestError(f"{ctx}: 'queue_counts_compact' must be a boolean")
        families[name] = {
            "id": fnv1a64(name),
            "source": (mdir / f["source"]).resolve(),
            "entry": str(f.get("entry", "main")),
            "defines": str_list(f.get("defines", []), "defines", ctx, DEFINE_RE),
            "extra": [(mdir / p).resolve() for p in str_list(f.get("include_dirs", []), "include_dirs", ctx)],
            "desc_text": desc_text,
            "problem": family_problem,
            "flags": u32(f.get("flags", 0), "flags", ctx),
            "compact": compact,
            "qc": queue_offset(f["queue_counts_off"], "queue_counts_off", ctx) if "queue_counts_off" in f else QUEUE_COUNTS_OFF,
            "qr": queue_offset(f["queue_rows_off"], "queue_rows_off", ctx) if "queue_rows_off" in f else QUEUE_ROWS_OFF,
            "rc": queue_offset(f["resolve_constants_off"], "resolve_constants_off", ctx) if "resolve_constants_off" in f
            else RESOLVE_CONSTANTS_OFF,
        }

    out: list[Entry] = []
    for idx, row in enumerate(rows):
        ctx = f"{manifest}: overrides[{idx}]"
        if not isinstance(row, dict) or not row.get("source"):
            raise ManifestError(f"{ctx}: missing 'source'")
        src = (mdir / row["source"]).resolve()
        h = str(row.get("hash", src.stem)).lower()
        if not HASH_RE.fullmatch(h):
            raise ManifestError(f"{ctx}: hash {h!r} is not 16 hex digits")
        stage = row.get("stage") or SUFFIX_STAGE.get(src.suffix.lower())
        if stage not in STAGES:
            raise ManifestError(f"{ctx}: unsupported stage {stage!r} for {src.name}")
        defines = str_list(row.get("defines", []), "defines", ctx, DEFINE_RE)
        extra = [(mdir / p).resolve() for p in str_list(row.get("include_dirs", []), "include_dirs", ctx)]
        entry_point = str(row.get("entry", "main"))
        problems: list[str] = []
        if src.suffix.lower() not in SUFFIX_STAGE:
            raise ManifestError(f"{ctx}: unsupported source type {src.name}")
        if not src.is_file():
            problems.append(f"missing source {src.name}")

        # The description: a desc file, inline text, the family bundle, a sidecar next to the source, or none.
        desc_text, desc_from = row.get("desc_text"), "inline"
        if desc_text is not None and not isinstance(desc_text, str):
            raise ManifestError(f"{ctx}: 'desc_text' must be a string")
        if row.get("desc"):
            dp = mdir / str(row["desc"])
            if dp.is_file():
                desc_text, desc_from = dp.read_text(encoding="utf-8"), "file"
            elif stock_descs is not None and (stock_descs / f"{h}.desc").is_file():
                desc_text, desc_from = with_stock_abi((stock_descs / f"{h}.desc").read_text(encoding="utf-8")), "stock"
            else:
                desc_text, desc_from = None, "missing"
                problems.append(f"missing desc {dp.name}")
        elif desc_text is None and bundle:
            key = str(row.get("desc_key", "")).lower()
            if key:
                if key not in bundle:
                    raise ManifestError(f"{ctx}: desc_key {key!r} not in descs_file")
                desc_text, desc_from = bundle[key], "bundle"
            elif h in bundle:
                desc_text, desc_from = bundle[h], "bundle"
            elif row.get("shader_id") is not None and str(row["shader_id"]).lower() in bundle:
                desc_text, desc_from = bundle[str(row["shader_id"]).lower()], "bundle"
        if desc_text is None and desc_from not in ("missing",):
            for cand in (src.with_suffix(".desc"), src.parent / "stock.desc", mdir / "stock.desc"):
                if cand.is_file():
                    desc_text, desc_from = cand.read_text(encoding="utf-8"), "fallback"
                    break
            else:
                desc_from = "none"

        base = Compile(src, stage, entry_point, include_dirs(src, mdir, extra, pack), defines)
        e = Entry(h, family, stage, base, desc_text, desc_from, problems=problems)

        batched = row.get("batched", False)
        if not isinstance(batched, bool):
            raise ManifestError(f"{ctx}: 'batched' must be a boolean")
        fam_name = row.get("batched_family")
        queue_keys = ("queue_counts_compact", "queue_counts_off", "queue_rows_off", "resolve_constants_off")
        if fam_name is not None:
            if not isinstance(fam_name, str) or fam_name not in families:
                raise ManifestError(f"{ctx}: unknown batched_family {fam_name!r}")
            if stage != "cs":
                raise ManifestError(f"{ctx}: batched_family is for compute entries only")
            f = families[fam_name]
            variant = u32(row.get("batched_variant", 0), "batched_variant", ctx)
            base_flags = f["flags"] | u32(row.get("batched_flags", 0), "batched_flags", ctx)
            compact = row.get("queue_counts_compact", f["compact"])
            if not isinstance(compact, bool):
                raise ManifestError(f"{ctx}: 'queue_counts_compact' must be a boolean")
            qc = queue_offset(row["queue_counts_off"], "queue_counts_off", ctx) if "queue_counts_off" in row else f["qc"]
            qr = queue_offset(row["queue_rows_off"], "queue_rows_off", ctx) if "queue_rows_off" in row else f["qr"]
            rc = (queue_offset(row["resolve_constants_off"], "resolve_constants_off", ctx)
                  if "resolve_constants_off" in row else f["rc"])
            if compact:
                flags = pack_queue_flags(base_flags, True, qc, qr, rc)
            elif "queue_counts_compact" in row:
                flags = base_flags & 0xFE
            else:
                flags = base_flags
            e.batched = Compile(f["source"], stage, f["entry"], include_dirs(f["source"], mdir, f["extra"], pack),
                                (*f["defines"], "BATCHED_COMPUTE_DISPATCH=1"))
            e.batched_desc_text = f["desc_text"]
            if f["id"] or variant or flags:
                e.batched_meta = f"{f['id']:016x} {variant} {flags}\n"
            if not f["source"].is_file():
                e.problems.append(f"missing batched family source {f['source'].name}")
            if f["problem"]:
                e.problems.append(f["problem"])
        elif any(k in row for k in queue_keys):
            raise ManifestError(f"{ctx}: queue_counts_* keys need a batched_family")
        elif batched:
            if stage not in ("cs", "ms", "ps"):
                raise ManifestError(f"{ctx}: 'batched' is for cs, ms and ps entries only")
            extra_define = "BATCHED_MESH_DRAW=1" if stage in ("ms", "ps") else "BATCHED_COMPUTE_DISPATCH=1"
            e.batched = Compile(src, stage, entry_point, base.include_dirs, (*defines, extra_define))
        out.append(e)
    return out


def parse_pack(pack: Path, stock_descs: Path | None) -> tuple[list[Entry], list[str]]:
    """Every entry of every family; families whose manifest is malformed are reported and skipped."""
    entries: list[Entry] = []
    errors: list[str] = []
    seen: set[str] = set()
    for manifest in sorted(pack.glob("*/manifest.toml")):
        try:
            family = parse_manifest(manifest, pack, stock_descs)
        except (ManifestError, tomllib.TOMLDecodeError, json.JSONDecodeError) as e:
            errors.append(str(e))
            continue
        for e in family:
            if e.hash in seen:
                errors.append(f"{manifest}: duplicate hash {e.hash}")
                continue
            seen.add(e.hash)
            entries.append(e)
    return entries, errors


# ---------------------------------------------------------------- SPIR-V


def ensure_position_invariant(spv: bytes) -> bytes:
    """Adds Invariant to every BuiltIn Position output (geometry stages), as the shared builder does."""
    if len(spv) < 20 or len(spv) % 4:
        return spv
    words = list(struct.unpack(f"<{len(spv) // 4}I", spv))
    if words[0] != 0x07230203:
        return spv
    invariant_vars: set[int] = set()
    invariant_members: set[tuple[int, int]] = set()
    inserts: list[tuple[int, tuple[int, ...]]] = []
    i = 5
    while i < len(words):
        count, op = words[i] >> 16, words[i] & 0xFFFF
        if count == 0 or i + count > len(words):
            return spv
        if op == 54:  # OpFunction: past the annotations
            break
        if op == 71 and count >= 3:  # OpDecorate
            if words[i + 2] == 18:
                invariant_vars.add(words[i + 1])
            elif words[i + 2] == 11 and count >= 4 and words[i + 3] == 0:
                inserts.append((i + count, (0x00030047, words[i + 1], 18)))
        elif op == 72 and count >= 4:  # OpMemberDecorate
            if words[i + 3] == 18:
                invariant_members.add((words[i + 1], words[i + 2]))
            elif words[i + 3] == 11 and count >= 5 and words[i + 4] == 0:
                inserts.append((i + count, (0x00040048, words[i + 1], words[i + 2], 18)))
        i += count
    kept: list[tuple[int, tuple[int, ...]]] = []
    seen: set[tuple[int, ...]] = set()
    for at, ins in inserts:
        if (ins[0] == 0x00030047 and ins[1] in invariant_vars) or (
                ins[0] == 0x00040048 and (ins[1], ins[2]) in invariant_members) or ins in seen:
            continue
        seen.add(ins)
        kept.append((at, ins))
    if not kept:
        return spv
    out: list[int] = []
    prev = 0
    for at, ins in kept:
        out.extend(words[prev:at])
        out.extend(ins)
        prev = at
    out.extend(words[prev:])
    return struct.pack(f"<{len(out)}I", *out)


@dataclass
class Tools:
    dxc: str
    vk_env: str = "vulkan1.4"


def probe_vk_env(dxc: str) -> str:
    with tempfile.TemporaryDirectory(prefix="vkx-ovr-probe-") as td:
        src = Path(td) / "p.hlsl"
        src.write_text("[numthreads(1,1,1)] void main() {}\n")
        r = subprocess.run([dxc, "-spirv", "-fspv-target-env=vulkan1.4", "-T", "cs_6_6", "-E", "main",
                            "-Fo", str(Path(td) / "p.spv"), str(src)], capture_output=True, text=True)
        if r.returncode != 0 and "vulkan1.4" in r.stderr:
            return "vulkan1.3"
    return "vulkan1.4"


def compile_one(job: Compile, tools: Tools, work: Path) -> tuple[bytes | None, str, str]:
    """(SPIR-V or None, failure kind or "", first error text)."""
    out = work / "out.spv"
    defs = [f"-D{d}" for d in job.defines]
    if job.source.suffix.lower() == ".hlsl":
        cmd = [tools.dxc, "-spirv", f"-fspv-target-env={tools.vk_env}", "-fvk-use-scalar-layout",
               "-enable-16bit-types", "-T", job.profile, "-E", job.entry,
               *[a for d in job.include_dirs for a in ("-I", str(d))], *defs, "-Fo", str(out), str(job.source)]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=work)
        if r.returncode != 0 or not out.is_file():
            return None, "compile", first_error(r.stderr)
    else:
        raw = work / "raw.spv"
        r = subprocess.run(["glslangValidator", "-V", "--target-env", "vulkan1.4", "-S", STAGES[job.stage][1],
                            *[f"-I{d}" for d in job.include_dirs], *defs, str(job.source), "-o", str(raw)],
                           capture_output=True, text=True, cwd=work)
        if r.returncode != 0:
            return None, "compile", first_error(r.stdout + r.stderr)
        r = subprocess.run(["spirv-opt", "--target-env=vulkan1.4", "--scalar-block-layout", "-O", "--preserve-bindings",
                            "--preserve-spec-constants", str(raw), "-o", str(out)], capture_output=True, text=True)
        if r.returncode != 0:
            return None, "optimize", first_error(r.stderr)
    spv = out.read_bytes()
    if job.stage in ("vs", "es", "ms", "gs"):
        spv = ensure_position_invariant(spv)
        out.write_bytes(spv)
    r = subprocess.run(["spirv-val", "--target-env", "vulkan1.4", "--scalar-block-layout", str(out)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return None, "validate", first_error(r.stderr + r.stdout)
    return spv, "", ""


def first_error(text: str) -> str:
    for line in text.splitlines():
        if "error" in line.lower():
            return line.strip()
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    return lines[0] if lines else "(no message)"


def error_kind(kind: str, text: str) -> str:
    """A failure message without its paths, positions and names, to group failures."""
    t = re.sub(r"^.*?:\d+:\d+:\s*", "", text)
    t = re.sub(r"'[^']*'", "'_'", t)
    t = re.sub(r"\"[^\"]*\"", "\"_\"", t)
    t = re.sub(r"\b\d+\b", "N", t)
    t = re.sub(r"%\w+", "%_", t)
    return f"{kind}: {t[:160]}"


def inside_git_tree(path: Path) -> Path | None:
    p = path.resolve()
    for d in (p, *p.parents):
        if (d / ".git").exists():
            return d
    return None


def write_atomic(dest: Path, data: bytes) -> None:
    tmp = dest.with_name(f".{dest.name}.tmp")
    tmp.write_bytes(data)
    tmp.replace(dest)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("pack", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("-j", "--jobs", type=int, default=8)
    ap.add_argument("--dxc", default=os.environ.get("DXC") or shutil.which("dxc") or "/usr/bin/dxc")
    ap.add_argument("--stock-descs", type=Path)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--only", type=Path, help="build only the hashes listed (one per line)")
    ap.add_argument("--parse-only", action="store_true")
    args = ap.parse_args(argv)

    entries, errors = parse_pack(args.pack.resolve(), args.stock_descs.resolve() if args.stock_descs else None)
    if args.only:
        wanted = {l.strip()[:16].lower() for l in args.only.read_text().splitlines() if l.strip()}
        entries = [e for e in entries if e.hash in wanted]
    jobs: dict[Compile, list[tuple[Entry, str]]] = {}
    for e in entries:
        jobs.setdefault(e.base, []).append((e, "base"))
        if e.batched is not None:
            jobs.setdefault(e.batched, []).append((e, "batched"))
    desc_from: dict[str, int] = {}
    for e in entries:
        desc_from[e.desc_from] = desc_from.get(e.desc_from, 0) + 1
    print(f"overrides: {len(entries)} entries in {len({e.family for e in entries})} families, "
          f"{sum(1 for e in entries if e.batched)} batched, {len(jobs)} compiles; descriptions: "
          + ", ".join(f"{k} {v}" for k, v in sorted(desc_from.items())), file=sys.stderr)
    for err in errors:
        print(f"overrides: manifest error: {err}", file=sys.stderr)
    for e in entries:
        for p in e.problems:
            print(f"overrides: {e.family} {e.hash}: {p}", file=sys.stderr)
    if args.parse_only:
        return 1 if errors else 0

    if args.out is None:
        ap.error("--out is required unless --parse-only")
    if (repo := inside_git_tree(args.out)) is not None:
        ap.error(f"--out {args.out} is inside the git work tree {repo}; build outside every repository")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    tools = Tools(args.dxc, probe_vk_env(args.dxc))

    results: dict[Compile, tuple[bytes | None, str, str]] = {}
    work_root = Path(tempfile.mkdtemp(prefix="vkx-ovr-", dir=out))
    try:
        def run(item: tuple[int, Compile]) -> tuple[Compile, tuple[bytes | None, str, str]]:
            n, job = item
            work = work_root / f"j{n}"
            work.mkdir()
            if not job.source.is_file():
                return job, (None, "source", f"missing {job.source.name}")
            try:
                return job, compile_one(job, tools, work)
            finally:
                shutil.rmtree(work, ignore_errors=True)

        done = 0
        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            for job, res in pool.map(run, enumerate(jobs)):
                results[job] = res
                done += 1
                if done % 1000 == 0:
                    print(f"overrides: {done}/{len(jobs)} compiled", file=sys.stderr)
    finally:
        shutil.rmtree(work_root, ignore_errors=True)

    rows: list[str] = ["hash\tfamily\tstage\tpart\tresult\tdesc\tdetail"]
    counts: dict[str, int] = {}
    kinds: dict[str, int] = {}
    for e in entries:
        spv, kind, text = results[e.base]
        part_results = [("base", spv, kind, text)]
        if e.batched is not None:
            bspv, bkind, btext = results[e.batched]
            part_results.append(("batched", bspv, bkind, btext))
        ok = all(p[1] is not None for p in part_results)
        if ok:
            write_atomic(out / f"{e.hash}.spv", spv)
            if e.desc_text is not None:
                write_atomic(out / f"{e.hash}.desc", e.desc_text.encode())
            if e.batched is not None:
                write_atomic(out / f"{e.hash}.batched.spv", part_results[1][1])
                if e.batched_desc_text is not None:
                    write_atomic(out / f"{e.hash}.batched.desc", e.batched_desc_text.encode())
                if e.batched_meta is not None:
                    write_atomic(out / f"{e.hash}.batched.meta", e.batched_meta.encode())
        for part, pspv, pkind, ptext in part_results:
            result = "ok" if pspv is not None else pkind
            counts[result] = counts.get(result, 0) + 1
            if pspv is None:
                k = error_kind(pkind, ptext)
                kinds[k] = kinds.get(k, 0) + 1
            rows.append(f"{e.hash}\t{e.family}\t{e.stage}\t{part}\t{result}\t{e.desc_from}\t"
                        f"{ptext.replace(chr(9), ' ')[:400]}")
    if args.report:
        args.report.write_text("\n".join(rows) + "\n")
    print(f"overrides: {sum(1 for e in entries if all(results[c][0] is not None for c in [e.base] + ([e.batched] if e.batched else [])))}"
          f" of {len(entries)} entries built; parts: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())),
          file=sys.stderr)
    for k, v in sorted(kinds.items(), key=lambda kv: -kv[1])[:40]:
        print(f"overrides: {v:6d}  {k}", file=sys.stderr)
    return 0 if not kinds and not errors else 1


if __name__ == "__main__":
    sys.exit(main())
