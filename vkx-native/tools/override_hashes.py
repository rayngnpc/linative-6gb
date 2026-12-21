#!/usr/bin/env python3
"""Lists the program hashes a shader override pack's manifests name, one row each:
hash, stage, family directory, source, and whether its description sidecar is present.

  override_hashes.py PACK_DIR > hashes.tsv

The pack directory is passed explicitly (it is never copied into this tree). Reads manifests only."""
import sys, tomllib
from pathlib import Path

def main():
    pack = Path(sys.argv[1])
    print("hash\tstage\tfamily\tsource\tdesc")
    for manifest in sorted(pack.glob("*/manifest.toml")):
        try:
            t = tomllib.loads(manifest.read_text())
        except Exception as e:  # report, keep going
            print(f"# {manifest.parent.name}: unreadable manifest: {e}", file=sys.stderr)
            continue
        descs_file = t.get("descs_file")
        for o in t.get("overrides", []):
            h = str(o.get("hash", "")).lower()
            if len(h) != 16:
                continue
            desc = "inline" if "desc_text" in o else ("bundle" if descs_file and (manifest.parent / descs_file).exists() else
                    ("file" if o.get("desc") and (manifest.parent / o["desc"]).exists() else
                     ("missing" if o.get("desc") or descs_file else "none")))
            print(f"{h}\t{o.get('stage', 'cs')}\t{manifest.parent.name}\t{o.get('source', '')}\t{desc}")

main()
