"""The hang watcher, started next to a run (python3 -I hangwatch.py --dir D --pid P --start T).

Watch for vkx device startup or the older decoration bake milestone. After
20 seconds without progress, attempt a thread dump and record thread state
even if the OS denies debugger attachment. Stop after two reports.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nativ64_launcher import procs  # noqa: E402

BEGUN = re.compile(rb"decoration bake|\bgpu\.device +name=|\bgfx\.boot_compute_drain |\bmetrics\.frames +(?:n=\d+ +)?fps=")
PROGRESS = re.compile(rb"first bind pipeline|frame saved|decoration bake|skin-bake|host pipeline shaders|frame times:"
                      rb"|\bmetrics\.frames +(?:n=\d+ +)?fps=|\bgfx\.(?:boot_compute_drain|graphics_pso_miss|compute_cold_dispatch) "
                      rb"|\bgpu\.present_picture +(?:n=\d+ +)?frame=|^\[frames\] \d+ presents in ")
DUMP = ["timeout", "25", "gdb", "-nx", "-batch", "-iex", "set auto-load off", "-p", "{pid}", "-ex", "set pagination off", "-ex", "thread apply all bt 14"]


class LogCounter:
    """Reads the log as it grows and counts its progress lines."""

    def __init__(self, path: Path):
        self.path = path
        self.offset = 0
        self.rest = b""
        self.count = 0
        self.begun = False

    def poll(self) -> None:
        try:
            with open(self.path, "rb") as f:
                f.seek(self.offset)
                data = f.read()
        except FileNotFoundError:
            return
        self.offset += len(data)
        lines = (self.rest + data).split(b"\n")
        self.rest = lines.pop()
        for line in lines:
            if BEGUN.search(line):
                self.begun = True
            if PROGRESS.search(line):
                self.count += 1


def thread_states(pid: int) -> bytes:
    """The process's own threads only. No permissions changes or stack reads."""
    lines = ["Thread states before debugger attachment (tid, state, CPU ticks, wait, name):"]
    try:
        tasks = list((Path("/proc") / str(pid) / "task").iterdir())
    except OSError as exc:
        return f"Thread list unavailable: {exc}\n".encode()
    for task in tasks:
        try:
            info = task.joinpath("stat").read_bytes().decode(errors="replace")
            name, _, rest = info.rpartition(") ")
            fields = rest.split()
            if len(fields) < 13:
                continue
            ticks = int(fields[11]) + int(fields[12])
            try:
                wait = task.joinpath("wchan").read_text().strip()
            except OSError:
                wait = "unavailable"
            lines.append(f"{task.name} {fields[0]} {ticks} {wait} {name.partition('(')[2]!r}")
        except (OSError, ValueError):
            continue  # a thread may exit during enumeration
    return ("\n".join(lines) + "\n").encode()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--name", default=procs.TITLE)
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--still", type=float, default=20.0)
    ap.add_argument("--most", type=int, default=2)
    ap.add_argument("--dump", nargs="+", default=DUMP, help="stack command; {pid} is replaced")
    a = ap.parse_args(argv)

    d = Path(a.dir)
    log = LogCounter(d / "title.log")
    written, last, still = 0, -1, 0.0
    while True:
        time.sleep(a.interval)
        log.poll()
        titles = procs.descendants_named(a.pid, a.start, a.name)
        if not titles:
            if not procs.alive(a.pid, a.start):
                return 0
            continue
        if not log.begun:
            continue
        if log.count == last:
            still += a.interval
        else:
            still, last = 0.0, log.count
        if still >= a.still and written < a.most:
            written += 1
            still = 0.0
            out = d / f"stacks-{written}.txt"
            cmd = [w.replace("{pid}", str(titles[0].pid)) for w in a.dump]
            if not procs.alive(titles[0].pid, titles[0].start):
                continue
            with open(out, "xb") as f:
                f.write(time.strftime("%H:%M:%S\n").encode())
                f.write(thread_states(titles[0].pid))
                f.flush()
                status = "thread states written; debugger unavailable"
                try:
                    result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=60)
                    if result.returncode == 0:
                        status = "stacks written"
                    else:
                        f.write(f"Debugger exited {result.returncode}. Thread states above may still help.\n".encode())
                except (OSError, subprocess.TimeoutExpired) as e:
                    f.write(f"{e}\n".encode())
            print(f"{status}: {out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
