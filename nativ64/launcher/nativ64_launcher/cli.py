"""Command line: no option opens the window; the options work on the same core."""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

from . import (WINDOW_TITLE, bench, bench_script, compose, console, dependencies, desktop, history, paths, places,
               saves, scripts, ziplogs)
from .core import Core, PAD_PREFERENCE, find_runner, picker_rows, run_header
from .larp_saves import FAMILY_PATHS, Importer
from .save_export import Exporter
from .paths import mask_user
from .prepare import PrepareError, Progress
from .runs import RunError


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="nativ64-launcher", description="Settings and play runs for the nativ64 port.")
    ap.add_argument("--version", action="version", version=WINDOW_TITLE)
    # Developer options are always shown now; older desktop entries may still pass the flag.
    ap.add_argument("--developer", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--game-dir", help="the game folder (default: the parent of the nativ64 checkout)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--print-env", action="store_true", help="print the environment of the next run")
    g.add_argument("--play", action="store_true", help="start a play run with the current settings")
    ap.add_argument("--script-console", action="store_true",
                    help="with --play: give the run a control folder and the cheat hook, so that --lua can "
                         "send it lines")
    g.add_argument("--lua", metavar="LINE",
                   help="run one Lua line in the running game and print its answer (a run of --play "
                        "--script-console, or a --bench run that measures with a script)")
    g.add_argument("--script-start", metavar="FILE",
                   help="start a Lua script file in the running game (a run of --play --script-console); it "
                        "replaces a running script of the same file. A bare name is a file of the current folder, or else a "
                        "script that ships with the launcher")
    ap.add_argument("--script-arg", action="append", default=[], metavar="KEY=VALUE",
                    help="with --script-start: a start value, the script's args.KEY (a number when VALUE is one); "
                         "repeat it for more values")
    g.add_argument("--script-reload", nargs="?", const="", metavar="FILE",
                   help="read the script file again and run the new text (default: the last started file)")
    g.add_argument("--script-names", metavar="FILE",
                   help="load a name file (lines with a name and a native's id) into the running game: each name "
                        "becomes a Lua function for --lua and for scripts")
    g.add_argument("--script-stop", nargs="?", const="", metavar="FILE",
                   help="stop the script FILE, or every running script")
    g.add_argument("--script-status", action="store_true",
                   help="file, running or stopped or failed, threads, mean and highest cost per frame, last error")
    g.add_argument("--script-log", action="store_true", help="print the lines that scripts printed, and their errors")
    g.add_argument("--script-watch", metavar="FILE",
                   help="start the script file, then reload it after each change and print its lines (end with Ctrl-C)")
    g.add_argument("--places", nargs="?", const="lua", choices=places.FORMATS, metavar="FORMAT",
                   help="print the places saved in the game, read from its cheats-bookmarks.ini: lua (default) "
                        "gives one table line per place for a script, json a list; the heading is in degrees")
    g.add_argument("--camera-points", nargs="?", const="lua", choices=places.FORMATS, metavar="FORMAT",
                   help="print the camera points that scripts saved (camera.save_point), read from camera-points.ini: "
                        "lua (default) gives the point list of camera.path, json a list; angles in degrees")
    g.add_argument("--bench", action="store_true",
                   help="vkx benchmark: play with the current settings, measure a window of frames, take "
                        "screenshots, stop the run and write a report and a zip under <state>/benchmarks")
    g.add_argument("--bench-compare", nargs="+", type=Path, metavar="REPORT",
                   help="benchmark reports side by side (folders, zips or report.json files)")
    ap.add_argument("--bench-seconds", type=float, default=60.0, metavar="S", help="with --bench: the measured window (60)")
    ap.add_argument("--bench-warmup", type=float, default=30.0, metavar="S",
                    help="with --bench: seconds from the way into the game (title scene: the first frame) to the "
                         "window, trigger auto (30)")
    ap.add_argument("--bench-trigger", choices=("auto", "shift-f7"), default="auto",
                    help="with --bench: auto starts the window after the warm-up (the title screen if nothing is "
                         "pressed); shift-f7 waits until you press Shift+F7 in the game")
    ap.add_argument("--bench-prepare", action="store_true",
                    help="with --bench: run a Prepare first when the shaders are not ready, and report its time")
    ap.add_argument("--bench-scene", choices=("auto", "game", "title"), default="auto",
                    help="with --bench: game plays itself into the latest save (on a copy of the saves) and runs "
                         "a benchmark script; title measures the title screen; auto: game when this machine has a save (auto)")
    ap.add_argument("--bench-nav", metavar="STEPS",
                    help="with --bench: the steps into the game, comma separated: lit[:T], wait:S, "
                         "press:BUTTON[:HOLD], log:REGEX[:T] (default: bench.DEFAULT_NAV)")
    ap.add_argument("--bench-turn", type=float, default=bench.Options.turn, metavar="DEG_PER_S",
                    help="with --bench, game scene: degrees per second that the camera turns during the window; "
                         "positive turns right, 0 stands still (6: one full turn in 60 s)")
    ap.add_argument("--bench-keep-intro", action="store_true",
                    help="with --bench, game scene: show the intro movie (a benchmark skips it by default)")
    ap.add_argument("--bench-resolution", default="", metavar="WxH",
                    help="with --bench: the output size for this run only (default: the Resolution setting)")
    ap.add_argument("--bench-script", type=Path, metavar="FILE",
                    help="with --bench, game scene: after the way into the game, run a Lua script that measures "
                         "its own sections (bench.measure, bench.shot, bench.note; needs a nativ64-run built "
                         "with the feature scripting). A bare name is a file of the current folder, or else a "
                         "script that ships with the launcher")
    ap.add_argument("--bench-script-limit", type=float, default=bench_script.SCRIPT_TIMEOUT, metavar="S",
                    help="with --bench-script: stop a script that has not ended after this many seconds (600)")
    ap.add_argument("--bench-label", default="", metavar="TEXT", help="with --bench: a name for the report folder")
    ap.add_argument("--bench-out", type=Path, metavar="DIR", help="with --bench: the folder for reports")
    ap.add_argument("--bench-first-frame-timeout", type=float, default=900.0, metavar="S",
                    help="with --bench: give up when no frame was shown after this long (900)")
    g.add_argument("--prepare", action="store_true",
                   help="translate the shaders without starting the title")
    g.add_argument("--stop", action="store_true", help="send SIGTERM to a prepare, else to the current run's title")
    g.add_argument("--history", action="store_true", help="list past runs")
    g.add_argument("--presets", action="store_true",
                   help="list the presets: yours and the built-in profiles (marked built-in)")
    g.add_argument("--detect-controllers", action="store_true", help="list controller choices for Play")
    ap.add_argument("--show-all-devices", action="store_true", help="include rejected devices with --detect-controllers")
    ap.add_argument("--controller", metavar="KEY", help="save a detected controller key, or auto for Automatic")
    g.add_argument("--list-pads", action="store_true", help="list controllers and the input backend used")
    g.add_argument("--check", action="store_true", help="run the runner's windowless import check")
    g.add_argument("--install-desktop-entry", action="store_true", help="add the launcher to the desktop menu")
    g.add_argument("--zip-logs", nargs="?", const="", metavar="RUN",
                   help="zip a run's logs and the settings for a bug report, the user's name masked, no saves "
                        "(default: the newest run)")
    g.add_argument("--import-saves", nargs="?", const="", metavar="SRC",
                   help="list larp, Victory and VictoryX saves, or import from SRC")
    g.add_argument("--export-saves", type=Path, metavar="DIR", help="export versioned saves to a prefix or folder")
    ap.add_argument("--save-family", type=str.lower, choices=[f.lower() for f in FAMILY_PATHS],
                    help="with --export-saves: choose the build folder inside a prefix (default: larp)")
    g.add_argument("--export-zip", type=Path, metavar="FILE", help="save native containers in a new ZIP file")
    g.add_argument("--backup-saves", action="store_true", help="back up current saves")
    g.add_argument("--list-backups", action="store_true", help="list save backups")
    g.add_argument("--restore-saves", metavar="NAME", help="back up current saves and replace them with a listed backup")
    ap.add_argument("--scan-deep", action="store_true", help="with --import-saves: also scan mounted drives")
    ap.add_argument("--dry-run", action="store_true", help="preview a save import without writing")
    ap.add_argument("--config", action="append", metavar="ID", help="advanced: resolve ambiguous provider spelling or use ~none for no ID")
    ap.add_argument("--overwrite", action="store_true", help="replace existing containers when importing")
    ap.add_argument("--load-preset", metavar="NAME",
                    help="load a preset or built-in profile into the settings, as the Settings page's Load "
                         "does (before --card)")
    ap.add_argument("--card", choices=paths.CARDS,
                    help="store the graphics card of the next runs and prepares, as the Settings page does: "
                         "nvidia or amd; config.toml's card_nvidia "
                         "and card_amd name them")
    ap.add_argument("--kill", action="store_true", help="with --stop: SIGKILL instead of SIGTERM")
    return ap


def follow_prepare(core: Core, out, poll: float = 0.2) -> int:
    """Prints the prepare's lines as they come; its exit code. Ctrl-C stops the prepare."""
    log = core.preparer.log
    progress = Progress()
    offset, rest = 0, b""
    stopping = gone = False
    missing = None
    while True:
        try:
            try:
                with open(log, "rb") as f:
                    f.seek(offset)
                    data = f.read()
            except FileNotFoundError:
                data = b""
            offset += len(data)
            lines = (rest + data).split(b"\n")
            rest = lines.pop()
            for raw in lines:
                line = raw.decode("utf-8", "replace")
                progress.feed(line)
                if "cannot open shared object file" in line:
                    missing = dependencies.detect(line) or missing
                if not line.startswith("exit "):
                    print(mask_user(line), file=out, flush=True)
            if progress.exit is not None:
                if progress.exit and missing:
                    print(missing.message, file=out)
                core.preparer.finish()  # the card record of a prepare that did everything
                return progress.exit
            if not core.preparer.running():
                if gone:
                    print("the prepare ended without an exit line", file=out)
                    return 1
                gone = True  # (read the log once more: the exit line comes just before the end)
            time.sleep(poll)
        except KeyboardInterrupt:
            if not stopping:
                stopping = True
                core.preparer.stop()
                print("stopping the prepare (it finishes the item in hand)", file=out, flush=True)


def history_table(core: Core, out) -> None:
    cur = core.current_run()
    runs = history.load_all(core.paths.runs, core.cache, cur.dir if cur else None)
    print(f"{'run':<22} {'start':<16} {'length':>8} {'exit':>5} {'front':>6} {'world':>6} {'min':>5} "
          f"{'p25':>5} {'p75':>5} save  differs", file=out)
    for r in runs:
        s = r.summary
        w, f = s.get("world") or {}, s.get("front") or {}
        num = lambda d, k: f"{d[k]:.1f}" if k in d else "-"  # noqa: E731
        diff = "unknown" if r.differs is None else (", ".join(d.split("    [")[0] for d in r.differs) or "-")
        print(f"{r.name:<22} {time.strftime('%Y-%m-%d %H:%M', time.localtime(r.start)):<16} "
              f"{history.fmt_length(r.length):>8} {'up' if r.running else (r.exit if r.exit is not None else '-'):>5} "
              f"{num(f, 'median'):>6} {num(w, 'median'):>6} {num(w, 'min'):>5} {num(w, 'p25'):>5} {num(w, 'p75'):>5} "
              f"{'yes' if s.get('saves') else 'no':<5} {diff}", file=out)


def presets_list(core: Core, out) -> None:
    """One line a preset: its name, then "built-in" and whether it has been played, or "yours"."""
    presets = core.presets
    names = presets.names()
    width = max((len(n) for n in names), default=0)
    for name in names:
        if presets.is_builtin(name):
            p = presets.profiles()[name]
            what = "built-in, " + ("played" if p.played else "never run")
        elif name in presets.profiles():
            what = "yours, in place of the built-in"
        else:
            what = "yours"
        print(f"{name:<{width}}  {what}", file=out)


def main(argv: list[str] | None = None, core: Core | None = None, out=None, err=None) -> int:
    out = out or sys.stdout
    err = err or sys.stderr
    ap = parser()
    a = ap.parse_args(argv)
    if a.save_family and not a.export_saves:
        ap.error("--save-family requires --export-saves DIR")
    if a.scan_deep and a.import_saves != "":
        ap.error("--scan-deep requires --import-saves without SRC")
    if (a.dry_run or a.overwrite or a.config is not None) and not a.import_saves:
        ap.error("--dry-run, --overwrite and --config require --import-saves SRC")
    stores = a.load_preset is not None or a.card is not None or a.controller is not None
    save_action = any([a.export_saves, a.export_zip, a.backup_saves, a.list_backups, a.restore_saves is not None])
    if save_action and stores:
        ap.error("manage saves separately from changing settings")
    if a.import_saves is not None and stores:
        ap.error("import saves separately from changing settings")
    bench_opts = [o for o in ("bench_seconds", "bench_warmup", "bench_trigger", "bench_label",
                              "bench_out", "bench_first_frame_timeout", "bench_prepare", "bench_scene", "bench_nav", "bench_turn",
                              "bench_resolution", "bench_keep_intro", "bench_script", "bench_script_limit")
                  if getattr(a, o) != ap.get_default(o)]
    if bench_opts and not a.bench:
        ap.error("--" + bench_opts[0].replace("_", "-") + " requires --bench")
    if a.bench_script_limit != ap.get_default("bench_script_limit") and not a.bench_script:
        ap.error("--bench-script-limit requires --bench-script")
    if a.script_arg and a.script_start is None:
        ap.error("--script-arg requires --script-start")
    bad_args = [arg for arg in a.script_arg if not scripts.START_ARG.fullmatch(arg)]
    if bad_args:
        ap.error(f"--script-arg {bad_args[0]!r} is not KEY=VALUE with a Lua name as KEY and no spaces")
    if a.script_console and not a.play:
        ap.error("--script-console requires --play")
    action = any([a.bench, a.bench_compare, a.print_env, a.play, a.prepare, a.stop, a.history, a.presets, a.check,
                  a.lua is not None, a.script_start is not None, a.script_reload is not None, a.script_names is not None, a.script_stop is not None,
                  a.script_status, a.script_log, a.script_watch is not None, a.places is not None,
                  a.camera_points is not None,
                  a.list_pads, a.detect_controllers, a.install_desktop_entry,
                  a.zip_logs is not None, a.import_saves is not None, save_action])
    core = core or Core(paths.load(game=a.game_dir))
    if (a.bench or a.play or a.print_env) and core.display_size is None:
        from .core import probe_display_size
        core.display_size = probe_display_size()  # Auto's "Screen" size, as the window finds it
    if not action and not stores:
        try:
            from .gui import run_gui
        except ImportError as e:
            if missing := dependencies.detect(str(e)):
                print(missing.message, file=err)
                return 1
            if e.name != "PySide6" and not (e.name or "").startswith("PySide6."):
                raise
            print("The launcher window needs PySide6 and Python 3.11 or newer.\n"
                  "Arch/CachyOS: sudo pacman -S pyside6\n"
                  "Fedora: sudo dnf install python3-pyside6\n"
                  "Debian/Ubuntu: sudo apt install python3-pyside6.qtwidgets\n"
                  "Other distributions: python3 -m pip install --user PySide6\n"
                  "./run.sh --help lists the command-line actions, which work without PySide6.", file=err)
            return 1
        return run_gui(core)

    if a.load_preset is not None:
        try:
            core.load_preset(a.load_preset)
        except KeyError:
            print(f"no preset named {a.load_preset!r} (--presets lists them)", file=err)
            return 1
        print(f"preset loaded: {a.load_preset}", file=err)
    if a.card is not None:
        s = core.table.by_id(compose.CARD_ID)
        core.store.set(s.id, a.card)
        print(f"card: {s.choice_for(a.card).label} ({core.paths.card_name(a.card)})", file=err)
    if a.controller is not None:
        if a.controller != "auto":
            code, inventory = core.list_pads(picker=True)
            if code or not any(p.usable and p.key == a.controller for p in picker_rows(inventory, True)):
                print("use a selectable key from --detect-controllers, or auto", file=err)
                return 1
        core.store.set(PAD_PREFERENCE, "" if a.controller == "auto" else a.controller)
    if stores and not action:
        return 0

    if save_action:
        try:
            if a.export_saves or a.export_zip:
                family = next(f for f in FAMILY_PATHS if f.lower() == (a.save_family or 'larp'))
                message = Exporter(core).run(a.export_saves or a.export_zip, portable=bool(a.export_zip), family=family)
            else:
                root = core.save_root()
                backups = root / saves.BACKUPS
                if a.list_backups:
                    message = "\n".join(p.name for p, _, _ in saves.list_backups(backups)) or "No backups found"
                elif a.backup_saves:
                    message = f"Backed up to {saves.backup(root, backups)}"
                else:
                    if not a.restore_saves or Path(a.restore_saves).name != a.restore_saves:
                        raise ValueError("Choose a backup name from --list-backups")
                    result = saves.restore(root, backups, backups / a.restore_saves, core.run_up)
                    message = f"Restored {a.restore_saves}."
                    if result.before:
                        message += f" Backup: {result.before}. Previous saves kept in {result.retained}."
                    if result.notice_warning:
                        message += f" {result.notice_warning}"
            print(mask_user(message), file=out)
            return 0
        except KeyboardInterrupt:
            return 130
        except (OSError, ValueError, RunError, saves.RestoreRefused) as e:
            print(mask_user(str(e)), file=err)
            return 1
    if a.import_saves is not None:
        importer = None
        try:
            importer = Importer(core)
            if a.import_saves:
                ok, text = importer.run(Path(a.import_saves), a.dry_run, a.overwrite, a.config)
                print(mask_user(text), file=out)
                return 0 if ok else 1
            print(mask_user(f"Destination: {importer.destination}"), file=out)
            hits = {}
            last = 0

            def diagnostic(text):
                print(mask_user(text), file=err)

            def progress(path):
                nonlocal last
                if walk and time.monotonic() - last >= .15:
                    diagnostic(path)
                    last = time.monotonic()

            for walk in ([False, True] if a.scan_deep else [False]):
                for hit in importer.discover(walk, progress=progress, diagnostic=diagnostic):
                    hits.setdefault(hit.path, hit)
            for hit in sorted(hits.values(), key=lambda h: h.newest, reverse=True):
                print(mask_user(hit.description()), file=out)
            if not hits:
                print("No readable saves found", file=out)
            return 0
        except KeyboardInterrupt:
            return 130
        except (OSError, ValueError, RunError) as e:
            if a.import_saves and importer is not None:
                print(mask_user(f"Destination: {importer.destination}"), file=err)
            print(mask_user(str(e)), file=err)
            return 1
    if a.install_desktop_entry:
        print(desktop.install(core.paths), file=out)
        return 0
    if a.print_env:
        c = core.compose().for_base(os.environ)
        try:
            run_header(c, *find_runner(core.paths, c))
        except (RunError, OSError) as e:
            c.errors.append(str(e))
        for line in c.errors + c.notes:
            for part in line.splitlines():
                print(f"# {part}", file=out)
        print(f"# hang watcher: {'on' if c.hang_watch else 'off'}", file=out)
        for line in c.header:
            print(f"# {line}", file=out)
        for line in c.lines():
            print(line, file=out)
        return 1 if c.errors else 0
    if a.bench_compare:
        try:
            print(bench.compare(a.bench_compare), file=out, end="")
        except (OSError, ValueError, KeyError, StopIteration) as e:
            print(f"cannot compare: {e}", file=err)
            return 1
        return 0
    if a.bench:
        opts = bench.Options(seconds=a.bench_seconds, warmup=a.bench_warmup, turn=a.bench_turn,
                             trigger=a.bench_trigger, label=a.bench_label, out=a.bench_out,
                             first_frame_timeout=a.bench_first_frame_timeout, prepare=a.bench_prepare,
                             scene=a.bench_scene, nav=a.bench_nav or bench.DEFAULT_NAV,
                             resolution=a.bench_resolution, keep_intro=a.bench_keep_intro, script=a.bench_script,
                             script_limit=a.bench_script_limit)
        try:
            bench.parse_nav(opts.nav)
        except (ValueError, re.error) as e:
            print(f"--bench-nav: {e}", file=err)
            return 2
        try:  # the values that the benchmark script gets in bench.options
            bench_script.options_prefix({"seconds": opts.seconds, "warmup": opts.warmup, "turn": opts.turn})
        except ValueError as e:
            print(f"--bench: {e}", file=err)
            return 2
        if opts.resolution:
            try:
                bench.parse_resolution(opts.resolution)
            except ValueError as e:
                print(f"--bench-resolution: {e}", file=err)
                return 2
        if opts.script:
            if opts.scene == "title" or opts.trigger != "auto":
                print("--bench-script: needs the game scene and the auto trigger", file=err)
                return 2
            try:
                bench_script.check(opts.script, opts.script_limit)
            except ValueError as e:
                print(f"--bench-script: {e}", file=err)
                return 2
        try:
            return bench.Bench(core, opts, say=lambda text: print(text, file=out, flush=True)).run()
        except (RunError, PrepareError, OSError) as e:
            print(mask_user(f"benchmark not finished: {e}"), file=out)
            return 1
    if a.play:
        for w in core.compose().warnings:
            print(mask_user(f"warning: {w}"), file=err)
        try:
            rec = core.play(console.console_variables if a.script_console else None)
        except RunError as e:
            print(mask_user(f"not started: {e}"), file=out)
            return 1
        print(rec.dir, file=out)
        return 0
    listings = ((a.places, places.places_file, places.read, places.render, "the places file holds no place"),
                (a.camera_points, places.points_file, places.read_points, places.render_points,
                 "the camera points file holds no point"))
    for fmt, file_of, reader, render, empty in listings:
        if fmt is None:
            continue
        try:
            found = reader(file_of(core.paths))
        except places.PlacesError as e:
            print(mask_user(str(e)), file=err)
            return 1
        if not found:
            print(empty, file=err)
        if found or fmt == "json":
            print(render(found, fmt), file=out)
        return 0
    if a.lua is not None:
        code, said = console.send_lua(core, a.lua)
        print(said, file=out if code == 0 else err)
        return code
    if a.script_watch is not None:
        try:
            return scripts.watch(core, a.script_watch, out, err)
        except KeyboardInterrupt:
            return 0
    script_call = (
        (a.script_start is not None, lambda: scripts.start(core, a.script_start, a.script_arg)),
        (a.script_reload is not None, lambda: scripts.reload(core, a.script_reload or None)),
        (a.script_names is not None, lambda: scripts.names(core, a.script_names)),
        (a.script_stop is not None, lambda: scripts.stop(core, a.script_stop)),
        (a.script_status, lambda: scripts.status(core)),
    )
    for wanted, call in script_call:
        if wanted:
            code, said = call()
            print(said, file=out if code == 0 else err)
            return code
    if a.script_log:
        code, lines = scripts.log_since(core)
        for _, text in lines:
            print(text, file=out if code == 0 else err)
        return code
    if a.prepare:
        try:
            core.prepare()
        except PrepareError as e:
            print(mask_user(f"not started: {e}"), file=out)
            return 1
        return follow_prepare(core, out)
    if a.stop and core.preparer.running():
        if not core.preparer.ours():
            pids = ", ".join(str(p.pid) for p in core.preparer.procs())
            print(f"a prepare not started by the launcher is up (pid {pids}): not signalled", file=out)
            return 1
        sent = core.preparer.stop(kill=a.kill)
        if not sent:
            print("no prepare process found yet", file=out)
            return 1
        print(f"{'SIGKILL' if a.kill else 'SIGTERM'} sent to the prepare {', '.join(map(str, sent))}", file=out)
        return 0
    if a.stop:
        rec = core.current_run()
        if rec is None:
            print("no run of this launcher is up", file=out)
            return 1
        sent = core.runner.stop(rec, kill=a.kill)
        if not sent:
            print(mask_user(f"no {rec.name} found for {rec.dir} yet"), file=out)
            return 1
        print(f"{'SIGKILL' if a.kill else 'SIGTERM'} sent to {', '.join(map(str, sent))}", file=out)
        return 0
    if a.history:
        history_table(core, out)
        return 0
    if a.presets:
        presets_list(core, out)
        return 0
    if a.zip_logs is not None:
        try:
            dest, put = ziplogs.write(core.paths, a.zip_logs)
        except (ziplogs.ZipError, OSError) as e:
            print(mask_user(f"no zip: {e}", core.paths.home), file=out)
            return 1
        for name, size in put:
            print(f"in the zip: {name} ({size} bytes)", file=out)
        kb = (dest.stat().st_size + 1023) // 1024
        print(mask_user(f"logs zipped ({kb} KB, the user's name masked, no saves): {dest}", core.paths.home), file=out)
        return 0
    if a.detect_controllers:
        code, text = core.list_pads(picker=True)
        if code:
            print(mask_user(text), file=err)
            if missing := dependencies.detect(text):
                print(missing.message, file=err)
            return 1
        rows = picker_rows(text, a.show_all_devices)
        for pad in rows:
            print(f"{pad.label}\t{pad.key}" if pad.usable else pad.label, file=out)
        if not rows:
            print("No controllers found.", file=out)
        return 0
    if a.list_pads or a.check:
        code, text = core.list_pads() if a.list_pads else core.check()
        print(mask_user(text.rstrip()), file=out)
        if code and (missing := dependencies.detect(text)):
            print(missing.message, file=out)
        if a.check:
            print(f"check: exit {code}", file=out)
        return 0 if code == 0 else 1
    return 0
