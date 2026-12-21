"""Maintenance > Benchmark: the vkx benchmark (`bench.Bench`, the same code as `--bench`) started from
the window, and the history of every benchmark in `<state>/benchmarks`.

Run starts one measured run in a worker thread, with the Bench's `progress` callback driving the
stage line. Stop sets `Options.cancel`: the run stops the game and still writes its report, with
the verdict "cancelled". Run is off while a game run or a Prepare is up, the rule `Bench.run`
checks itself. The history reads the reports through `bench.list_reports`, lists the folders it
can't read as unreadable rows, draws average fps and the 1% low across runs, and compares or
deletes the selected runs."""

from __future__ import annotations

import re
import shutil
import threading
import time
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt, Signal

from . import bench, theme
from .gui import Label, TextView, fixed_font, open_path, run_in_thread
from .paths import mask_user

STAGES = {
    "starting": "Starting",
    "first-frame": "First frame",
    "nav": "Getting into the game",
    "warmup": "Warm-up",
    "measure": "Measuring",
    "script": "Running the script",
    "done": "Done",
}
VERDICTS = {
    "completed": "Completed",
    "completed-with-errors": "Completed, with errors in the log",
    "completed-with-dark-screenshots": "Completed, but some screenshots were dark",
    "cancelled": "Cancelled",
    "ended": "The game ended before the measurement finished",
    "fatal": "The game stopped with a fatal error",
    "no-window": "vkx could not open its window",
    "no-first-frame": "No frame appeared",
    "no-trigger": "Shift+F7 was never pressed",
    "stalled": "The picture froze",
    "prepare-failed": "The Prepare did not finish",
    "completed-at-other-size": "Completed, but not at the requested size",
    "script-failed": "The script stopped (see the notes)",
    "no-scripts": "This nativ64-run cannot run the benchmark script (see the notes)",
    "interrupted": "Interrupted",
    "unreadable": "Unreadable report",
}
SCENES = (("auto", "Automatic"), ("game", "In game (loads your latest save)"), ("title", "Title screen"))
SCENE_NAMES = {"game": "In game", "title": "Title screen"}
SCENE_HINTS = {
    "auto": "In game when this machine has a save of play, otherwise the title screen.",
    "game": ("Plays itself into your latest save, then a script turns the camera while it measures. It plays on a "
             "copy of your saves, so the real ones are never touched. Needs a save of play: play once "
             "and save first."),
    "title": "Measures the title screen. No input is sent to the game.",
}
COLUMNS = ["Date", "Label", "Avg fps", "1% low", "p99 ms", "Hitches", "Verdict", "Scene", "Card", "Output",
           "Upscaler"]
NUMERIC = {"Avg fps": "fps", "1% low": "low_1pct", "p99 ms": "p99", "Hitches": "hitches"}
TREND_LIMIT = 30  # runs in the chart, newest on the right
# Older reports carry the settings under their larp-era names.
UPSCALER_KEYS = ("NATIV64_VKX_UPSCALER", "LARP_UPSCALER")
SCALE_KEYS = ("NATIV64_VKX_UPSCALER_SCALE", "LARP_UPSCALER_SCALE")
EMPTY_ROW = {"label": "", "scene": "", "nav_summary": "", "card": "", "driver": "", "output": "", "upscaler": "",
             "fps": None, "low_1pct": None, "low_01pct": None, "p50": None, "p99": None, "hitches": None,
             "first_frame": None, "gpu_util": None, "shots": [], "error": None, "zip": None}
READ_ERRORS = (OSError, ValueError, KeyError, TypeError, AttributeError, StopIteration)


def fmt(v, digits: int = 1) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def verdict_text(v: str) -> str:
    return VERDICTS.get(v, v)


def verdict_color(v: str) -> str:
    if v == "completed":
        return theme.GREEN
    if v == "cancelled":
        return theme.YELLOW
    if v.startswith("completed"):
        return theme.ORANGE
    return theme.RED


# -- reports

def _setting(lines, keys: tuple) -> str | None:
    for key in keys:
        for line in lines or ():
            if isinstance(line, str) and line.startswith(key + "="):
                return line.split("=", 1)[1].split("    [", 1)[0].strip()
    return None


def _stamp_time(name: str) -> float | None:
    m = re.match(r"(\d{8}-\d{6})", name)
    if not m:
        return None
    try:
        return time.mktime(time.strptime(m.group(1), "%Y%m%d-%H%M%S"))
    except ValueError:
        return None


def _zip_of(d: Path) -> Path | None:
    z = d.with_suffix(".zip")
    return z if z.is_file() else None


def nav_summary(r: dict) -> str:
    """How the benchmark got into the game, from the report's nav trace and input log."""
    trace = [t for t in r.get("nav") or () if isinstance(t, dict)]
    inputs = [x for x in r.get("input") or () if isinstance(x, (list, tuple))]
    if not trace and not inputs:
        return ""
    steps = [t for t in trace if t.get("step") != "end"]
    took = sum(t["took_s"] for t in steps if isinstance(t.get("took_s"), (int, float)))
    parts = [f"{len(steps)} steps in {took:.0f} s"] if steps else []
    presses = sum(1 for t in steps if t.get("kind") == "press")
    if presses:
        parts.append(f"{presses} button press{'es' if presses != 1 else ''}")
    if inputs:
        parts.append(f"{len(inputs)} input{'s' if len(inputs) != 1 else ''} sent")
    end = next((t for t in trace if t.get("step") == "end"), None)
    if end and end.get("picture"):
        parts.append(f"picture in game: {end['picture']}")
    elif steps and not end:
        parts.append("stopped before reaching the game")
    return ", ".join(parts)


def report_row(r: dict, path: Path) -> dict:
    """One benchmark as a history row: what the table and the chart show."""
    # A script run has no single window: its row is the mean over its sections.
    w = r.get("window") or (r.get("script") or {}).get("overall") or {}
    facts = (r.get("log") or {}).get("facts") or {}
    gpu = facts.get("gpu") or {}
    fm = w.get("frame_ms") or {}
    settings = (r.get("system") or {}).get("settings") or []
    up, scale = _setting(settings, UPSCALER_KEYS), _setting(settings, SCALE_KEYS)
    util = next((v.get("mean") for k, v in (w.get("telemetry") or {}).items()
                 if k.endswith("_util_pct") and not k.endswith("mem_util_pct") and isinstance(v, dict)), None)
    try:
        when = time.mktime(time.strptime(str(r["date"])[:19], "%Y-%m-%dT%H:%M:%S"))
    except (KeyError, ValueError):
        when = _stamp_time(path.name)
    scene = r.get("scene")
    return {**EMPTY_ROW, "path": path, "when": when, "label": r.get("label") or "",
            "scene": scene if isinstance(scene, str) else "", "nav_summary": nav_summary(r),
            "verdict": r.get("verdict") or r.get("outcome") or "?", "card": gpu.get("name") or "",
            "driver": gpu.get("driver") or "", "output": (facts.get("swapchain") or {}).get("extent") or "",
            "upscaler": " ".join(x for x in (up, scale) if x),
            "fps": w.get("fps_rendered", w.get("fps_mean_of_seconds")), "low_1pct": w.get("low_1pct_fps"),
            "low_01pct": w.get("low_01pct_fps"), "p50": fm.get("p50"), "p99": fm.get("p99"),
            "hitches": w.get("hitches"), "first_frame": (r.get("phases_s") or {}).get("first_present"),
            "gpu_util": util,
            "shots": [s["file"] for s in r.get("shots") or () if isinstance(s, dict) and s.get("file")],
            "zip": _zip_of(path)}


def _unreadable(d: Path, error: str) -> dict:
    return {**EMPTY_ROW, "path": d, "when": _stamp_time(d.name), "verdict": "unreadable", "error": error,
            "zip": _zip_of(d)}


def history_rows(root: Path, module=bench) -> list[dict]:
    """Every benchmark under `root` as a row, newest first: the reports `bench.list_reports` reads,
    and a row marked unreadable for each folder it leaves out."""
    rows, seen = [], set()
    for d, report in module.list_reports(root) if root.is_dir() else ():
        d = Path(d)
        seen.add(d.name)
        try:
            rows.append(report_row(report, d))
        except READ_ERRORS as e:
            rows.append(_unreadable(d, f"{type(e).__name__}: {e}"))
    if root.is_dir():
        for d in root.iterdir():
            if d.is_dir() and not d.is_symlink() and d.name not in seen:
                report = d / "report.json"
                why = "no report.json" if not report.exists() else "report.json can't be read"
                rows.append(_unreadable(d, why))
    rows.sort(key=lambda row: (row["when"] or 0, row["path"].name), reverse=True)
    return rows


def delete_run(root: Path, d: Path) -> None:
    """Remove one benchmark folder and its zip. Refuses anything that is not a folder directly
    under `root`."""
    d = Path(d)
    if d.parent.resolve() != Path(root).resolve() or not d.is_dir() or d.is_symlink():
        raise ValueError(f"not a benchmark folder: {d.name}")
    shutil.rmtree(d)
    z = d.with_suffix(".zip")
    if z.is_file():
        z.unlink()


def busy_reason(core, run_up=None) -> str:
    """Why a benchmark can't start now, or "" (the rule Bench.run checks itself)."""
    if core.preparer.running():
        return "Prepare is running. The benchmark can start once it ends."
    if (run_up and run_up()) or core.run_up():
        return "The game is running from the Play page. The benchmark can start once it ends."
    return ""


def filter_rows(rows: list[dict], card: str = "", text: str = "") -> list[dict]:
    """The rows for one card ("" for all) whose label, card or scene contains `text` (any case)."""
    text = text.strip().lower()
    out = []
    for r in rows:
        if card and r["card"] != card:
            continue
        if text and not any(text in r[k].lower() for k in ("label", "card", "scene")):
            continue
        out.append(r)
    return out


def trend_points(series: list[list], width: float, height: float, pad: float = 8.0):
    """Chart coordinates for several value series of the same length, oldest first. Returns
    (low, high, points) with points[i][j] an (x, y) pair or None where the value is missing. The
    y range starts at 0 and has some headroom; x spreads the runs evenly across the width."""
    values = [v for s in series for v in s if isinstance(v, (int, float))]
    n = max((len(s) for s in series), default=0)
    low, high = 0.0, (max(values) * 1.1 if values else 1.0) or 1.0
    usable_w, usable_h = max(1.0, width - 2 * pad), max(1.0, height - 2 * pad)
    points = []
    for s in series:
        row = []
        for j, v in enumerate(s):
            if not isinstance(v, (int, float)):
                row.append(None)
                continue
            x = pad + (usable_w / 2 if n == 1 else usable_w * j / (n - 1))
            y = pad + usable_h * (1 - (v - low) / (high - low))
            row.append((x, y))
        points.append(row)
    return low, high, points


class TrendChart(QtWidgets.QWidget):
    """Average fps and the 1% low across runs, oldest on the left. Hover a point to see its run."""
    SERIES = (("fps", "Avg fps", theme.SIG_ACCENT), ("low_1pct", "1% low", theme.SIG_MINT))
    LEFT = 44  # room for the axis labels

    def __init__(self):
        super().__init__()
        self.rows: list[dict] = []
        self.hover_idx: int | None = None
        self.setMouseTracking(True)
        self.setMinimumHeight(130)

    @staticmethod
    def _series():
        return (("fps", "Avg fps", theme.SIG_ACCENT), ("low_1pct", "1% low", theme.SIG_MINT))

    def set_rows(self, rows: list[dict]) -> None:
        """`rows` newest first, as the table lists them. Rows without a frame rate are left out."""
        usable = [r for r in rows if isinstance(r.get("fps"), (int, float))][:TREND_LIMIT]
        self.rows = list(reversed(usable))
        self.hover_idx = None
        self.update()

    def geometry_for(self):
        w, h = self.width() - self.LEFT, self.height() - 22
        return trend_points([[r.get(k) for r in self.rows] for k, _, _ in self._series()], w, h, 10)

    def paintEvent(self, _event) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QtGui.QColor(theme.PLOT))
        p.setPen(QtGui.QPen(QtGui.QColor(theme.RULE), 1))
        p.drawRect(self.rect().adjusted(0, 0, -1, -1))
        if not self.rows:
            p.setPen(QtGui.QColor(theme.MUTED))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No finished benchmark to chart yet")
            p.end()
            return
        low, high, pts = self.geometry_for()
        h = self.height() - 22
        base_y = 10 + (h - 20)
        p.setPen(QtGui.QPen(QtGui.QColor(theme.GUIDE), 1))
        for frac in (0.0, 0.5, 1.0):
            y = 10 + (h - 20) * (1 - frac)
            p.drawLine(QtCore.QPointF(self.LEFT, y), QtCore.QPointF(self.width() - 4, y))
            p.setPen(QtGui.QColor(theme.MUTED))
            p.drawText(QtCore.QRectF(0, y - 8, self.LEFT - 6, 16),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{low + (high - low) * frac:.0f}")
            p.setPen(QtGui.QPen(QtGui.QColor(theme.GUIDE), 1))
        series = self._series()
        for (key, name, color), row in zip(series, pts):
            line = [QtCore.QPointF(self.LEFT + x, y) for x, y in (pt for pt in row if pt)]
            if key == "fps" and len(line) > 1:
                fill = QtGui.QColor(color)
                fill.setAlpha(46)
                area = QtGui.QPolygonF([QtCore.QPointF(line[0].x(), base_y), *line,
                                        QtCore.QPointF(line[-1].x(), base_y)])
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(fill)
                p.drawPolygon(area)
            pen = QtGui.QPen(QtGui.QColor(color), 2)
            p.setPen(pen)
            if len(line) > 1:
                p.drawPolyline(QtGui.QPolygonF(line))
            p.setBrush(QtGui.QColor(color))
            for pt in line:
                p.drawEllipse(pt, 2.5, 2.5)
        if self.hover_idx is not None and 0 <= self.hover_idx < len(self.rows) and pts[0][self.hover_idx]:
            hx = self.LEFT + pts[0][self.hover_idx][0]
            cross = QtGui.QColor(theme.SIG_ACCENT)
            cross.setAlpha(120)
            p.setPen(QtGui.QPen(cross, 1))
            p.drawLine(QtCore.QPointF(hx, 10), QtCore.QPointF(hx, base_y))
            p.setBrush(Qt.BrushStyle.NoBrush)
            for (_, _, color), row in zip(series, pts):
                if row[self.hover_idx]:
                    hy = row[self.hover_idx][1]
                    p.setPen(QtGui.QPen(QtGui.QColor(color), 1.5))
                    p.drawRect(QtCore.QRectF(hx - 4, hy - 4, 8, 8))
        x = self.LEFT
        for key, name, color in series:
            p.setPen(QtGui.QColor(color))
            p.drawText(QtCore.QPointF(x, self.height() - 4), name)
            x += p.fontMetrics().horizontalAdvance(name) + 18
        p.end()

    def nearest(self, x: float) -> int | None:
        """The run whose point is closest to `x` (widget coordinates), within 12 px."""
        if not self.rows:
            return None
        _, _, pts = self.geometry_for()
        best, dist = None, 12.0
        for j, pt in enumerate(pts[0]):
            if pt and abs(self.LEFT + pt[0] - x) <= dist:
                best, dist = j, abs(self.LEFT + pt[0] - x)
        return best

    def tip(self, j: int) -> str:
        r = self.rows[j]
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(r["when"])) if r.get("when") else r["path"].name
        lines = [when + (f"  {r['label']}" if r["label"] else ""), r["card"] or "card unknown",
                 f"Avg fps {fmt(r['fps'])}, 1% low {fmt(r['low_1pct'])}, p99 {fmt(r['p99'], 2)} ms"]
        return "\n".join(lines)

    def mouseMoveEvent(self, event) -> None:
        j = self.nearest(event.position().x())
        if j != self.hover_idx:
            self.hover_idx = j
            self.update()
        if j is None:
            QtWidgets.QToolTip.hideText()
        else:
            QtWidgets.QToolTip.showText(event.globalPosition().toPoint(), mask_user(self.tip(j)), self)

    def leaveEvent(self, _event) -> None:
        if self.hover_idx is not None:
            self.hover_idx = None
            self.update()


class SortItem(QtWidgets.QTableWidgetItem):
    """A cell that sorts by its stored value (numbers as numbers, missing values last)."""

    def __lt__(self, other) -> bool:
        a, b = self.data(Qt.ItemDataRole.UserRole + 1), other.data(Qt.ItemDataRole.UserRole + 1)
        if a is None or b is None:
            return b is None and a is not None
        try:
            return a < b
        except TypeError:
            return str(a) < str(b)


class Signals(QtCore.QObject):
    said = Signal(str)
    ended = Signal(int, str)  # exit code, benchmark folder
    failed = Signal(str)
    loaded = Signal(int, object)  # generation, rows


class BenchWorker:
    """One Bench run in a thread. Its `say` lines and its end reach the page through signals; its
    progress is kept for the page's timer to show. Stop sets Options.cancel."""

    def __init__(self, core, opts, signals: "Signals", factory):
        self.signals = signals
        self.cancel = opts.cancel
        self.bench = factory(core, opts, say=lambda text: signals.said.emit(str(text)), progress=self._progress)
        self.thread: threading.Thread | None = None
        self.started = time.monotonic()
        self.last_progress: dict = {}

    def _progress(self, info) -> None:
        if isinstance(info, dict):
            self.last_progress = dict(info)

    def start(self) -> None:
        self.started = time.monotonic()
        self.thread = run_in_thread(self._run)

    def _run(self) -> None:
        try:
            code = self.bench.run()
        except Exception as e:  # a crash in the benchmark must not take the window with it
            self.signals.failed.emit(f"{type(e).__name__}: {e}")
            return
        self.signals.ended.emit(int(code), str(self.bench.dir))

    def stop(self) -> None:
        self.cancel.set()

    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def stage(self) -> str:
        return str(self.last_progress.get("state") or "starting")


class BenchPage(QtWidgets.QWidget):
    finished = Signal(str)  # the folder of a run that just ended

    def __init__(self, core, run_up=None, factory=None, module=bench):
        super().__init__()
        self.core, self.run_up, self.module = core, run_up, module
        self.factory = factory or module.Bench
        self.root = core.paths.state / "benchmarks"
        self.worker: BenchWorker | None = None
        self.stopping = False
        self.rows: list[dict] = []
        self.generation = 0
        self.result_dir: Path | None = None
        self.signals = Signals()
        self.signals.said.connect(self._said)
        self.signals.ended.connect(self._ended)
        self.signals.failed.connect(self._failed)
        self.signals.loaded.connect(self._loaded)

        # Run
        self.label = QtWidgets.QLineEdit()
        self.label.setPlaceholderText("Optional, for example 1440p DLSS")
        self.label.setMaxLength(60)
        self.seconds = QtWidgets.QSpinBox()
        self.seconds.setRange(10, 1800)
        self.seconds.setValue(int(module.Options.seconds))
        self.seconds.setSuffix(" s")
        self.warmup = QtWidgets.QSpinBox()
        self.warmup.setRange(0, 600)
        self.warmup.setValue(int(module.Options.warmup))
        self.warmup.setSuffix(" s")
        self.scene = QtWidgets.QComboBox()
        for value, text in SCENES:
            self.scene.addItem(text, value)
        self.scene.setCurrentIndex(max(0, self.scene.findData(module.Options.scene)))
        self.trigger = QtWidgets.QComboBox()
        self.trigger.addItem("Automatic, after the warm-up", "auto")
        self.trigger.addItem("When I press Shift+F7 in the game", "shift-f7")
        self.trigger_hint = Label("")
        self.trigger_hint.setWordWrap(True)
        self.trigger_hint.setObjectName("subtitle")
        self.trigger.currentIndexChanged.connect(self._trigger_hint)
        self.scene.currentIndexChanged.connect(self._trigger_hint)
        # Advanced: the camera turn while measuring and the input script that gets into the game.
        self.advanced_btn = QtWidgets.QPushButton("Advanced")
        self.advanced_btn.setCheckable(True)
        self.turn = QtWidgets.QDoubleSpinBox()
        self.turn.setRange(-360.0, 360.0)
        self.turn.setSingleStep(1.0)
        self.turn.setDecimals(1)
        self.turn.setSuffix(" °/s")
        self.turn.setValue(float(module.Options.turn))
        self.turn.setToolTip("How fast the camera turns while measuring, in degrees per second. Positive "
                             "turns right, negative left, 0 keeps the camera still.")
        self.turn.setMinimumWidth(90)
        self.nav = QtWidgets.QLineEdit(module.Options.nav)
        self.nav.setFont(fixed_font())
        self.nav.setCursorPosition(0)
        self.nav.setToolTip("The steps the benchmark plays to get from the title into your save, separated by "
                            "commas, for example lit:300 (wait up to 300 s for a lit picture), wait:5, press:A "
                            "and control:900 (wait up to 900 s until the game hands control to the player).")
        self.nav_reset = QtWidgets.QPushButton("Reset")
        self.nav_reset.clicked.connect(lambda: (self.nav.setText(module.Options.nav), self.nav.setCursorPosition(0)))
        self.advanced = QtWidgets.QWidget()
        adv = QtWidgets.QGridLayout(self.advanced)
        adv.setContentsMargins(0, 0, 0, 0)
        adv.addWidget(Label("Camera turn"), 0, 0)
        adv.addWidget(self.turn, 0, 1)
        adv.addWidget(Label("Input script"), 1, 0)
        adv.addWidget(self.nav, 1, 1, 1, 2)
        adv.addWidget(self.nav_reset, 1, 3)
        adv.addWidget(theme.label("Both apply only in game. The script's steps are described in the launcher "
                                  "guide under Benchmark.",
                                  "subtitle", wrap=True), 2, 1, 1, 3)
        adv.setColumnStretch(2, 1)
        self.advanced.setVisible(False)
        self.advanced_btn.toggled.connect(self.advanced.setVisible)
        self.prepare = QtWidgets.QCheckBox("Prepare first if the shaders aren't ready")
        self.run_btn = QtWidgets.QPushButton("Run benchmark")
        self.run_btn.setObjectName("primary")
        self.stop_btn = QtWidgets.QPushButton("Stop")
        self.stop_btn.setObjectName("stop")
        self.run_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop)
        self.state = Label("")
        self.state.setWordWrap(True)
        self.log = TextView()
        self.log.setMaximumBlockCount(400)
        self.log.setMinimumHeight(90)
        self.log.setMaximumHeight(140)

        form = QtWidgets.QGridLayout()
        form.addWidget(Label("Label"), 0, 0)
        form.addWidget(self.label, 0, 1, 1, 3)
        form.addWidget(Label("Measure for"), 1, 0)
        form.addWidget(self.seconds, 1, 1)
        form.addWidget(Label("Warm-up"), 1, 2)
        form.addWidget(self.warmup, 1, 3)
        form.addWidget(Label("Where"), 2, 0)
        form.addWidget(self.scene, 2, 1, 1, 3)
        form.addWidget(Label("Start"), 3, 0)
        form.addWidget(self.trigger, 3, 1, 1, 3)
        form.addWidget(self.trigger_hint, 4, 1, 1, 3)
        form.addWidget(self.prepare, 5, 1, 1, 2)
        form.addWidget(self.advanced_btn, 5, 3, Qt.AlignmentFlag.AlignRight)
        form.addWidget(self.advanced, 6, 0, 1, 4)
        form.setColumnStretch(1, 1)
        form.setColumnStretch(3, 1)
        buttons = QtWidgets.QHBoxLayout()
        buttons.addWidget(self.state, 1)
        buttons.addWidget(self.stop_btn)
        buttons.addWidget(self.run_btn)
        run_card = theme.Card()
        rl = QtWidgets.QVBoxLayout(run_card)
        rl.addWidget(theme.label("Run a benchmark", "heading"))
        rl.addWidget(theme.label("Starts the game with your current settings, measures it, then closes it. "
                                 "Each run keeps a report, screenshots and a zip you can attach to an issue.",
                                 "subtitle", wrap=True))
        rl.addLayout(form)
        rl.addLayout(buttons)
        rl.addWidget(self.log)

        # Result
        self.verdict = theme.label("", "heading", wrap=True)
        self.result_scene = Label("")
        self.result_scene.setWordWrap(True)
        self.stats = QtWidgets.QGridLayout()
        self.stat_values: dict[str, QtWidgets.QLabel] = {}
        names = ("Avg fps", "1% low", "0.1% low", "p50 ms", "p99 ms", "Hitches", "First frame", "GPU load")
        for i, name in enumerate(names):
            value = Label("")
            value.setObjectName("statValue")
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self.stat_values[name] = value
            title = Label(name.upper())
            title.setObjectName("statTitle")
            self.stats.addWidget(title, i // 4 * 2, i % 4)
            self.stats.addWidget(value, i // 4 * 2 + 1, i % 4)
        self.shots = QtWidgets.QHBoxLayout()
        self.result_open = QtWidgets.QPushButton("Open folder")
        self.result_zip = QtWidgets.QPushButton("Show zip")
        self.result_copy = QtWidgets.QPushButton("Copy zip path")
        self.result_open.clicked.connect(lambda: self.result_dir and open_path(self.result_dir))
        self.result_zip.clicked.connect(lambda: self.result_dir and open_path(self.result_dir.parent))
        self.result_copy.clicked.connect(self._copy_zip)
        self.result_note = Label("")
        self.result_note.setWordWrap(True)
        self.result_note.setObjectName("subtitle")
        rb = QtWidgets.QHBoxLayout()
        rb.addWidget(self.result_note, 1)
        for b in (self.result_open, self.result_zip, self.result_copy):
            rb.addWidget(b)
        self.result_card = theme.Card()
        res = QtWidgets.QVBoxLayout(self.result_card)
        res.addWidget(theme.label("Last result", "heading"))
        res.addWidget(self.verdict)
        res.addWidget(self.result_scene)
        res.addLayout(self.stats)
        res.addLayout(self.shots)
        res.addLayout(rb)
        self.result_card.hide()

        # History
        self.card_filter = QtWidgets.QComboBox()
        self.card_filter.addItem("All cards", "")
        self.text_filter = QtWidgets.QLineEdit()
        self.text_filter.setPlaceholderText("Filter by label, scene or card")
        self.card_filter.currentIndexChanged.connect(self._fill)
        self.text_filter.textChanged.connect(self._fill)
        self.chart = TrendChart()
        self.table = QtWidgets.QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setWordWrap(False)
        self.table.setMinimumHeight(180)
        self.table.itemSelectionChanged.connect(self._selection)
        self.table.itemDoubleClicked.connect(lambda item: self.show_result(self._row_of(item.row())))
        self.history_status = Label("")
        self.history_status.setWordWrap(True)
        self.refresh_btn = QtWidgets.QPushButton("Refresh")
        self.compare_btn = QtWidgets.QPushButton("Compare")
        self.compare_btn.setToolTip("Select two or more runs")
        self.open_btn = QtWidgets.QPushButton("Open folder")
        self.delete_btn = QtWidgets.QPushButton("Delete")
        self.delete_btn.setObjectName("dangerButton")
        self.refresh_btn.clicked.connect(self.reload)
        self.compare_btn.clicked.connect(self.compare)
        self.open_btn.clicked.connect(self._open_selected)
        self.delete_btn.clicked.connect(self.delete)
        filters = QtWidgets.QHBoxLayout()
        filters.addWidget(self.card_filter, 1)
        filters.addWidget(self.text_filter, 1)
        hb = QtWidgets.QHBoxLayout()
        hb.addWidget(self.history_status, 1)
        for b in (self.refresh_btn, self.compare_btn, self.open_btn, self.delete_btn):
            hb.addWidget(b)
        self.compare_card = theme.Card("compareCard")
        cc = QtWidgets.QHBoxLayout(self.compare_card)
        cc.setContentsMargins(12, 8, 12, 8)
        cc.setSpacing(18)
        self.compare_pair = Label("")
        self.compare_pair.setObjectName("subtitle")
        cc.addWidget(self.compare_pair, 1)
        self.compare_metrics: dict[str, tuple[QtWidgets.QLabel, QtWidgets.QLabel]] = {}
        for title in ("Avg FPS", "1% Low", "p99 ms"):
            col = QtWidgets.QVBoxLayout()
            col.setSpacing(1)
            hdr = theme.label(title.upper(), "kpiLabel")
            val = Label("")
            delta = theme.label("", "deltaFlat")
            row_l = QtWidgets.QHBoxLayout()
            row_l.setContentsMargins(0, 0, 0, 0)
            row_l.setSpacing(6)
            row_l.addWidget(val)
            row_l.addWidget(delta)
            col.addWidget(hdr)
            col.addLayout(row_l)
            cc.addLayout(col)
            self.compare_metrics[title] = (val, delta)
        self.compare_card.hide()

        hist_card = theme.Card()
        hl = QtWidgets.QVBoxLayout(hist_card)
        hl.addWidget(theme.label("Performance history", "heading"))
        hl.addLayout(filters)
        hl.addWidget(self.chart)
        hl.addWidget(self.compare_card)
        hl.addWidget(self.table, 1)
        hl.addLayout(hb)

        inner = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(inner)
        lay.setContentsMargins(22, 16, 22, 16)
        lay.setSpacing(14)
        lay.addWidget(run_card)
        lay.addWidget(self.result_card)
        lay.addWidget(hist_card, 1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(inner)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

        self._trigger_hint()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(500)
        self.tick()
        self._selection()

    # -- run
    def by_hand(self) -> bool:
        return self.trigger.currentData() == "shift-f7"

    def _trigger_hint(self) -> None:
        if self.by_hand():
            text = ("You play: load a save, go where you want to measure and press Shift+F7. The "
                    "measurement starts at that press, with no warm-up and no input from the benchmark.")
        else:
            text = SCENE_HINTS.get(self.scene.currentData(), "")
        self.trigger_hint.setText(text)
        if hasattr(self, "timer"):
            self.tick()

    def options(self):
        return self.module.Options(seconds=float(self.seconds.value()), warmup=float(self.warmup.value()),
                                   trigger=self.trigger.currentData(), label=self.label.text().strip(),
                                   prepare=self.prepare.isChecked(), scene=self.scene.currentData(),
                                   turn=float(self.turn.value()), nav=self.nav.text().strip() or self.module.Options.nav)

    def running(self) -> bool:
        return self.worker is not None and self.worker.running()

    def start(self) -> None:
        if self.running():
            return
        reason = busy_reason(self.core, self.run_up)
        if reason:
            self.state.setText(reason)
            return
        self.log.clear()
        self.stopping = False
        self.worker = BenchWorker(self.core, self.options(), self.signals, self.factory)
        self.worker.start()
        self.tick()

    def stop(self) -> None:
        if self.running():
            self.stopping = True
            self.worker.stop()
            self.tick()

    def tick(self) -> None:
        running = self.running()
        reason = "" if running else busy_reason(self.core, self.run_up)
        self.run_btn.setEnabled(not running and not reason)
        self.stop_btn.setEnabled(running and not self.stopping)
        for w in (self.label, self.seconds, self.trigger, self.prepare, self.turn, self.nav, self.nav_reset):
            w.setEnabled(not running)
        self.warmup.setEnabled(not running and not self.by_hand())
        self.scene.setEnabled(not running and not self.by_hand())
        if running:
            elapsed = int(time.monotonic() - self.worker.started)
            clock = f"{elapsed // 60}:{elapsed % 60:02d}"
            if self.stopping:
                self.state.setText(f"Stopping: the game closes and the report is written. {clock}")
            else:
                stage = STAGES.get(self.worker.stage(), self.worker.stage())
                fps = self.worker.last_progress.get("fps_last_s")
                extra = f", {fps:.0f} fps" if isinstance(fps, (int, float)) else ""
                self.state.setText(f"{stage}, {clock}{extra}")
        elif reason:
            self.state.setText(reason)
        elif self.state.text().startswith(("Prepare is running", "The game is running")):
            self.state.setText("")

    def _said(self, text: str) -> None:
        self.log.appendPlainText(mask_user(text.rstrip()))

    def _ended(self, code: int, folder: str) -> None:
        self.worker = None
        self.stopping = False
        d = Path(folder)
        if not (d / "report.json").is_file():
            self.state.setText("The benchmark did not start. The box above says why.")
            self.reload()
            self.tick()
            return
        self.state.setText("Finished." if code == 0 else "Ended early. The report says why.")
        self.show_result(d)
        self.reload()
        self.finished.emit(folder)
        self.tick()

    def _failed(self, text: str) -> None:
        self.worker = None
        self.stopping = False
        self.state.setText(mask_user(f"The benchmark failed: {text}"))
        self.reload()
        self.tick()

    # -- result
    def show_result(self, d: Path | None) -> None:
        if d is None:
            return
        try:
            row = report_row(self.module.load_report(d), d)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            row = None
            self.verdict.setText(mask_user(f"Unreadable report: {type(e).__name__}: {e}"))
            self.verdict.setStyleSheet(f"color: {theme.RED};")
            self.result_scene.setText("")
        self.result_dir = d
        self.result_card.show()
        while self.shots.count():
            w = self.shots.takeAt(0).widget()
            if w:
                w.deleteLater()
        if row is None:
            for v in self.stat_values.values():
                v.setText("")
            return
        self.verdict.setText(verdict_text(row["verdict"]))
        self.verdict.setStyleSheet(f"color: {verdict_color(row['verdict'])};")
        where = SCENE_NAMES.get(row["scene"], row["scene"])
        self.result_scene.setText(mask_user(". ".join(x for x in (
            f"Where: {where}" if where else "",
            f"Getting into the game: {row['nav_summary']}" if row["nav_summary"] else "") if x)))
        values = {"Avg fps": fmt(row["fps"]), "1% low": fmt(row["low_1pct"]), "0.1% low": fmt(row["low_01pct"]),
                  "p50 ms": fmt(row["p50"], 2), "p99 ms": fmt(row["p99"], 2), "Hitches": fmt(row["hitches"]),
                  "First frame": f"{fmt(row['first_frame'])} s" if row["first_frame"] is not None else "",
                  "GPU load": f"{fmt(row['gpu_util'], 0)}%" if row["gpu_util"] is not None else ""}
        for name, v in values.items():
            self.stat_values[name].setText(v or "n/a")
        for rel in row["shots"][:4]:
            pix = QtGui.QPixmap(str(d / rel))
            if pix.isNull():
                continue
            thumb = QtWidgets.QToolButton()
            thumb.setIcon(QtGui.QIcon(pix.scaled(160, 90, Qt.AspectRatioMode.KeepAspectRatio,
                                                 Qt.TransformationMode.SmoothTransformation)))
            thumb.setIconSize(QtCore.QSize(160, 90))
            thumb.setToolTip(Path(rel).stem)
            thumb.setAutoRaise(True)
            thumb.clicked.connect(lambda _=False, p=d / rel: open_path(p))
            self.shots.addWidget(thumb)
        self.shots.addStretch(1)
        z = row["zip"]
        self.result_zip.setEnabled(z is not None)
        self.result_copy.setEnabled(z is not None)
        self.result_note.setText(mask_user(f"Zip: {z.name}") if z else "No zip for this run.")

    def _copy_zip(self) -> None:
        if self.result_dir is None:
            return
        z = self.result_dir.with_suffix(".zip")
        QtWidgets.QApplication.clipboard().setText(str(z))
        self.result_note.setText(mask_user(f"Copied: {z}"))

    # -- history
    def reload(self, wait: bool = False) -> None:
        self.generation += 1
        gen, root = self.generation, self.root
        self.history_status.setText("Reading benchmarks…")

        def work():
            try:
                rows = history_rows(root, self.module)
            except OSError:
                rows = []
            self.signals.loaded.emit(gen, rows)
        if wait:
            work()
            QtWidgets.QApplication.processEvents()
        else:
            run_in_thread(work)

    def _loaded(self, gen: int, rows: list) -> None:
        if gen != self.generation:
            return
        self.rows = rows
        current = self.card_filter.currentData()
        with QtCore.QSignalBlocker(self.card_filter):
            self.card_filter.clear()
            self.card_filter.addItem("All cards", "")
            for card in sorted({r["card"] for r in rows if r["card"]}):
                self.card_filter.addItem(card, card)
            self.card_filter.setCurrentIndex(max(0, self.card_filter.findData(current)))
        self._fill()

    def shown(self) -> list[dict]:
        return filter_rows(self.rows, self.card_filter.currentData() or "", self.text_filter.text())

    def _fill(self) -> None:
        rows = self.shown()
        self.table.setSortingEnabled(False)
        self.table.setRowCount(0)
        for r in rows:
            when = time.strftime("%Y-%m-%d %H:%M", time.localtime(r["when"])) if r["when"] else ""
            cells = {"Date": (when, r["when"]), "Label": (r["label"], r["label"]), "Scene": (SCENE_NAMES.get(r["scene"], r["scene"]), r["scene"]),
                     "Card": (r["card"], r["card"]),
                     "Output": (r["output"], r["output"]), "Upscaler": (r["upscaler"], r["upscaler"]),
                     "Verdict": (verdict_text(r["verdict"]), r["verdict"])}
            for col, key in NUMERIC.items():
                v = r[key]
                cells[col] = (fmt(v, 2 if key == "p99" else 1), v)
            row = self.table.rowCount()
            self.table.insertRow(row)
            for c, name in enumerate(COLUMNS):
                text, key = cells[name]
                item = SortItem(mask_user(text))
                item.setData(Qt.ItemDataRole.UserRole + 1, key)
                if name in NUMERIC:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if c == 0:
                    item.setData(Qt.ItemDataRole.UserRole, str(r["path"]))
                    item.setToolTip(mask_user(str(r["path"]) + (f"\n{r['error']}" if r["error"] else "")))
                if r["error"]:
                    item.setForeground(QtGui.QColor(theme.MUTED))
                self.table.setItem(row, c, item)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(COLUMNS.index("Date"), Qt.SortOrder.DescendingOrder)
        self.table.setColumnHidden(COLUMNS.index("Scene"), not any(r["scene"] for r in rows))
        self.table.resizeColumnsToContents()
        self.chart.set_rows(rows)
        total = len(self.rows)
        self.history_status.setText(f"{len(rows)} of {total} benchmarks" if len(rows) != total
                                    else f"{total} benchmark{'s' if total != 1 else ''}")
        self._selection()

    def _row_of(self, table_row: int) -> Path | None:
        item = self.table.item(table_row, 0)
        return Path(item.data(Qt.ItemDataRole.UserRole)) if item else None

    def selected(self) -> list[Path]:
        rows = sorted({i.row() for i in self.table.selectionModel().selectedRows()})
        return [p for p in (self._row_of(r) for r in rows) if p]

    def _readable(self, paths: list[Path]) -> list[Path]:
        bad = {r["path"] for r in self.rows if r["error"]}
        return [p for p in paths if p not in bad]

    def _selection(self) -> None:
        sel = self.selected()
        readable = self._readable(sel)
        self.compare_btn.setEnabled(len(readable) >= 2)
        self.open_btn.setEnabled(len(sel) == 1)
        self.delete_btn.setEnabled(bool(sel) and not self.running())
        self._update_compare(readable)

    def _update_compare(self, paths: list[Path]) -> None:
        if len(paths) < 2:
            self.compare_card.hide()
            return
        by_path = {r["path"]: r for r in self.rows}
        pair = [by_path[p] for p in paths[:2] if p in by_path]
        if len(pair) < 2:
            self.compare_card.hide()
            return
        pair.sort(key=lambda r: (r["when"] or 0, r["path"].name))
        a, b = pair
        def _tag(r: dict) -> str:
            return r["label"] or (time.strftime("%m-%d %H:%M", time.localtime(r["when"])) if r.get("when") else r["path"].name)
        self.compare_pair.setText(f"A: {_tag(a)}  \u2192  B: {_tag(b)}")
        specs = (("Avg FPS", "fps", 1, True), ("1% Low", "low_1pct", 1, True), ("p99 ms", "p99", 2, False))
        for title, key, digits, higher_better in specs:
            val_lbl, delta_lbl = self.compare_metrics[title]
            va, vb = a.get(key), b.get(key)
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                val_lbl.setText(f"{fmt(va, digits)} \u2192 {fmt(vb, digits)}")
                diff = vb - va
                if higher_better and va > 0:
                    d_text = f"{diff / va * 100:+.1f}%"
                else:
                    d_text = f"{diff:+.{digits}f}" + (" ms" if key == "p99" else "")
                good = (diff > 0) if higher_better else (diff < 0)
                obj = "deltaFlat" if abs(diff) < 1e-6 else ("deltaGood" if good else "deltaBad")
            else:
                val_lbl.setText("n/a")
                d_text, obj = "—", "deltaFlat"
            delta_lbl.setText(d_text)
            delta_lbl.setObjectName(obj)
            theme.polish(delta_lbl)
        self.compare_card.show()

    def _open_selected(self) -> None:
        sel = self.selected()
        if sel:
            open_path(sel[0])

    def compare(self) -> None:
        paths = self._readable(self.selected())
        if len(paths) < 2:
            return
        try:
            text = self.module.compare(paths)
        except (OSError, ValueError, KeyError, TypeError, StopIteration) as e:
            text = f"Could not compare these runs: {type(e).__name__}: {e}"
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Compare benchmarks")
        view = TextView()
        view.setFont(fixed_font())
        view.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)
        view.setPlainText(mask_user(text))
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(dlg.accept)
        lay = QtWidgets.QVBoxLayout(dlg)
        lay.addWidget(view, 1)
        row = QtWidgets.QHBoxLayout()
        row.addStretch(1)
        row.addWidget(close)
        lay.addLayout(row)
        dlg.resize(980, 160 + 26 * len(paths))
        self.compare_dialog = dlg
        dlg.open()

    def delete(self) -> None:
        sel = self.selected()
        if not sel or self.running():
            return
        names = "\n".join(p.name for p in sel[:10]) + ("\n…" if len(sel) > 10 else "")
        answer = QtWidgets.QMessageBox.question(
            self, "Delete benchmarks",
            f"Delete {len(sel)} benchmark{'s' if len(sel) != 1 else ''} and {'their' if len(sel) != 1 else 'its'} "
            f"zip? This can't be undone.\n\n{names}")
        if answer != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        errors = []
        for p in sel:
            try:
                delete_run(self.root, p)
            except (OSError, ValueError) as e:
                errors.append(f"{p.name}: {e}")
            if self.result_dir == p:
                self.result_dir = None
                self.result_card.hide()
        self.reload()
        if errors:
            self.history_status.setText(mask_user("Not deleted: " + "; ".join(errors)))
