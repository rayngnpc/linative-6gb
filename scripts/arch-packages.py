"""Unpacks Arch Linux packages (generic x86-64 builds) into a folder, for appimage.sh.

    python3 -I scripts/arch-packages.py --cache DIR --dest DIR PACKAGE...

The AppImage's glibc, Python, Qt and the libraries they need come from Arch's own core and extra
repositories, built for any x86-64 CPU, not from the build machine (whose distribution may build
for newer CPUs only). This reads the repositories' databases from the mirror, downloads each
named package once into --cache, checks it against the SHA-256 the database gives, and unpacks
it into --dest. Only the named packages are taken, not their dependencies: appimage.sh stops when
a library it needs is not in --dest. ARCH_MIRROR changes the mirror (default
https://geo.mirror.pkgbuild.com).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

REPOS = ("core", "extra")


def fetch(url: str, to: Path) -> None:
    tmp = to.with_name(to.name + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    os.replace(tmp, to)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def read_db(path: Path) -> dict[str, dict[str, str]]:
    """name -> {filename, sha256, version} of one repository database (a gzip tar of desc files)."""
    out: dict[str, dict[str, str]] = {}
    with tarfile.open(path) as t:
        for m in t:
            if not m.name.endswith("/desc"):
                continue
            fields: dict[str, list[str]] = {}
            key = None
            for line in t.extractfile(m).read().decode().splitlines():
                if line.startswith("%") and line.endswith("%"):
                    key = line.strip("%")
                    fields[key] = []
                elif line and key:
                    fields[key].append(line)
            out[fields["NAME"][0]] = {"filename": fields["FILENAME"][0], "sha256": fields["SHA256SUM"][0],
                                      "version": fields["VERSION"][0]}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("packages", nargs="+")
    a = ap.parse_args()
    mirror = os.environ.get("ARCH_MIRROR", "https://geo.mirror.pkgbuild.com").rstrip("/")
    a.cache.mkdir(parents=True, exist_ok=True)
    a.dest.mkdir(parents=True, exist_ok=True)
    found: dict[str, tuple[str, dict[str, str]]] = {}
    for repo in REPOS:
        db = a.cache / f"{repo}.db"
        fetch(f"{mirror}/{repo}/os/x86_64/{repo}.db", db)
        for name, d in read_db(db).items():
            found.setdefault(name, (repo, d))
    missing = [p for p in a.packages if p not in found]
    if missing:
        print(f"arch-packages: not in {'/'.join(REPOS)}: {' '.join(missing)}", file=sys.stderr)
        return 1
    for p in a.packages:
        repo, d = found[p]
        pkg = a.cache / d["filename"]
        if not pkg.is_file() or sha256(pkg) != d["sha256"]:
            fetch(f"{mirror}/{repo}/os/x86_64/{d['filename']}", pkg)
        if sha256(pkg) != d["sha256"]:
            print(f"arch-packages: {d['filename']}: SHA-256 differs from the {repo} database", file=sys.stderr)
            return 1
        subprocess.run(["tar", "--zstd", "-xf", str(pkg), "-C", str(a.dest), "--exclude=.*"], check=True)
        print(f"{p} {d['version']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
