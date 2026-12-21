#!/usr/bin/env bash
# Runs the port from a source build: ./build.sh first, then ./run.sh [options] as the release's
# run.sh (./run.sh --help lists the options).
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
[[ -x $root/build/stage/run.sh ]] || { echo "run.sh: nothing built yet: run ./build.sh first" >&2; exit 1; }
exec "$root/build/stage/run.sh" "$@"
