"""The launcher's look: sharp neutral-charcoal telemetry deck (#0C0D10 backing, 0px corners,
1px subtle hairlines, #60BEFF telemetry accent, IBM Plex / Inter typography, Lucide SVGs)."""

from __future__ import annotations

import atexit
import shutil
import tempfile
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

try:  # Some distributions package PySide6's QtSvg apart: without it the icons stay blank.
    from PySide6 import QtSvg
except ImportError:
    QtSvg = None
from PySide6.QtCore import Qt

# Theme definitions: "default" (neutral obsidian telemetry) and "vice" (GTA 6 / Town City neon twilight).
THEMES: dict[str, dict[str, str]] = {
    "default": {
        "BASE": "#0C0D10",
        "SIDEBAR": "#090A0D",
        "PLOT": "#121418",
        "CARD": "#101216",
        "CARD_HOVER": "#1A1D24",
        "FIELD": "#16181E",
        "ACTIVE_TAB": "#1A4C7A",
        "NAV_ACTIVE": "#15181F",
        "LINE": "#22252D",
        "RULE": "#1A1D24",
        "GUIDE": "#272A34",
        "TEXT": "#F2F5F9",
        "SUBTEXT": "#A8B0BC",
        "MUTED": "#7D8694",
        "SIG_ACCENT": "#60BEFF",
        "SIG_ACCENT_HOVER": "#7CCBFF",
        "SIG_ACCENT_PRESS": "#48A8E8",
        "ON_ACCENT": "#090A0D",
        "SIG_MINT": "#4AD0B2",
        "SIG_WARN": "#F7BB46",
        "SIG_BAD": "#F46060",
        "HUE_DISPLAY": "#A78BFA",
        "HUE_MEMORY": "#F080BE",
        "HUE_RENDERER": "#7AA2FF",
        "HUE_STORAGE": "#8690A0",
        "OK_BG": "#102220",
        "OK_LINE": "#214D46",
        "WARN_BG": "#1E190E",
        "WARN_LINE": "#4A3B19",
        "RUN_BG": "#102436",
        "RUN_LINE": "#2A5B8A",
        "DANGER_BG": "#130F11",
        "DANGER_LINE": "#2E1C20",
        "DANGER_TEXT": "#F47878",
        "DANGER_BUTTON": "#261519",
        "DANGER_BUTTON_HOVER": "#361A1E",
        "HOVER_BORDER": "#363B47",
    },
    "vice": {
        "BASE": "#0D0914",
        "SIDEBAR": "#09060E",
        "PLOT": "#120D1C",
        "CARD": "#120D1B",
        "CARD_HOVER": "#1E162E",
        "FIELD": "#191326",
        "ACTIVE_TAB": "#4A1942",
        "NAV_ACTIVE": "#24112C",
        "LINE": "#2D2042",
        "RULE": "#221833",
        "GUIDE": "#33254D",
        "TEXT": "#F7F1FA",
        "SUBTEXT": "#C4B5D9",
        "MUTED": "#8B7AA3",
        "SIG_ACCENT": "#FF4D94",
        "SIG_ACCENT_HOVER": "#FF70AB",
        "SIG_ACCENT_PRESS": "#D93678",
        "ON_ACCENT": "#0D0914",
        "SIG_MINT": "#38E8E1",
        "SIG_WARN": "#FFB84D",
        "SIG_BAD": "#FF5277",
        "HUE_DISPLAY": "#A875FF",
        "HUE_MEMORY": "#FF6EC7",
        "HUE_RENDERER": "#5EEAD4",
        "HUE_STORAGE": "#9D8BB8",
        "OK_BG": "#0D2426",
        "OK_LINE": "#1D595B",
        "WARN_BG": "#241A0E",
        "WARN_LINE": "#5C401A",
        "RUN_BG": "#0E262B",
        "RUN_LINE": "#288B8E",
        "DANGER_BG": "#1B0D16",
        "DANGER_LINE": "#541E36",
        "DANGER_TEXT": "#FF7CA3",
        "DANGER_BUTTON": "#321322",
        "DANGER_BUTTON_HOVER": "#471B30",
        "HOVER_BORDER": "#4C336E",
    },
    "amber": {
        "BASE": "#0B0A08",
        "SIDEBAR": "#080705",
        "PLOT": "#110F0B",
        "CARD": "#100E0B",
        "CARD_HOVER": "#1C1812",
        "FIELD": "#17140F",
        "ACTIVE_TAB": "#4A3210",
        "NAV_ACTIVE": "#1E170D",
        "LINE": "#2B241A",
        "RULE": "#1E1912",
        "GUIDE": "#332B1E",
        "TEXT": "#F7F3EB",
        "SUBTEXT": "#C2B8A3",
        "MUTED": "#8A806E",
        "SIG_ACCENT": "#F5A623",
        "SIG_ACCENT_HOVER": "#FFB845",
        "SIG_ACCENT_PRESS": "#D48B14",
        "ON_ACCENT": "#0B0A08",
        "SIG_MINT": "#5AC8FA",
        "SIG_WARN": "#F7BB46",
        "SIG_BAD": "#F46060",
        "HUE_DISPLAY": "#C084FC",
        "HUE_MEMORY": "#F472B6",
        "HUE_RENDERER": "#5AC8FA",
        "HUE_STORAGE": "#9CA3AF",
        "OK_BG": "#0E2029",
        "OK_LINE": "#214D63",
        "WARN_BG": "#241B0C",
        "WARN_LINE": "#5E4316",
        "RUN_BG": "#241B0C",
        "RUN_LINE": "#6E4E18",
        "DANGER_BG": "#180E0D",
        "DANGER_LINE": "#52231E",
        "DANGER_TEXT": "#F47878",
        "DANGER_BUTTON": "#2E1513",
        "DANGER_BUTTON_HOVER": "#421D1A",
        "HOVER_BORDER": "#473A26",
    },
}

THEME_ORDER = ("default", "vice", "amber")
THEME_LABELS = {"default": "Telemetry", "vice": "GTA 6 Town City", "amber": "Amber Avionics"}
CURRENT = "default"

# Active palette globals (updated in place by _load_palette / set_theme).
BASE = THEMES["default"]["BASE"]
SIDEBAR = THEMES["default"]["SIDEBAR"]
PLOT = THEMES["default"]["PLOT"]
CARD = THEMES["default"]["CARD"]
CARD_HOVER = THEMES["default"]["CARD_HOVER"]
FIELD = THEMES["default"]["FIELD"]
ACTIVE_TAB = THEMES["default"]["ACTIVE_TAB"]
NAV_ACTIVE = THEMES["default"]["NAV_ACTIVE"]
LINE = THEMES["default"]["LINE"]
RULE = THEMES["default"]["RULE"]
GUIDE = THEMES["default"]["GUIDE"]
TEXT = THEMES["default"]["TEXT"]
SUBTEXT = THEMES["default"]["SUBTEXT"]
MUTED = THEMES["default"]["MUTED"]
SIG_ACCENT = THEMES["default"]["SIG_ACCENT"]
SIG_ACCENT_HOVER = THEMES["default"]["SIG_ACCENT_HOVER"]
SIG_ACCENT_PRESS = THEMES["default"]["SIG_ACCENT_PRESS"]
ON_ACCENT = THEMES["default"]["ON_ACCENT"]
SIG_MINT = THEMES["default"]["SIG_MINT"]
SIG_WARN = THEMES["default"]["SIG_WARN"]
SIG_BAD = THEMES["default"]["SIG_BAD"]
HUE_TIMING = SIG_ACCENT
HUE_WORK = SIG_MINT
HUE_DISPLAY = THEMES["default"]["HUE_DISPLAY"]
HUE_MEMORY = THEMES["default"]["HUE_MEMORY"]
HUE_RENDERER = THEMES["default"]["HUE_RENDERER"]
HUE_STORAGE = THEMES["default"]["HUE_STORAGE"]
OK_BG = THEMES["default"]["OK_BG"]
OK_LINE = THEMES["default"]["OK_LINE"]
WARN_BG = THEMES["default"]["WARN_BG"]
WARN_LINE = THEMES["default"]["WARN_LINE"]
RUN_BG = THEMES["default"]["RUN_BG"]
RUN_LINE = THEMES["default"]["RUN_LINE"]
DANGER_BG = THEMES["default"]["DANGER_BG"]
DANGER_LINE = THEMES["default"]["DANGER_LINE"]
DANGER_TEXT = THEMES["default"]["DANGER_TEXT"]
DANGER_BUTTON = THEMES["default"]["DANGER_BUTTON"]
DANGER_BUTTON_HOVER = THEMES["default"]["DANGER_BUTTON_HOVER"]
HOVER_BORDER = THEMES["default"]["HOVER_BORDER"]

# Semantic aliases kept for existing callers and tests.
PINK = SIG_ACCENT
ORANGE = SIG_WARN
YELLOW = SIG_WARN
TEAL = SIG_ACCENT
PURPLE = HUE_DISPLAY
GREEN = SIG_MINT
RED = SIG_BAD

# Sharp 0px corner system across all panels, buttons, inputs, tabs, and tags.
PANEL_RADIUS = 0
NOTICE_RADIUS = 0
TAG_RADIUS = 0
BAR_RADIUS = 0
BUTTON_RADIUS = 0
FIELD_RADIUS = 0
PRIMARY_RADIUS = 0
DANGER_RADIUS = 0

FONT_SANS = '"Inter", "IBM Plex Sans", "Roboto", "Noto Sans", sans-serif'
FONT_MONO = '"JetBrains Mono", "IBM Plex Mono", "Roboto Mono", monospace'


def pill_min_height(radius: int, pad_v: int, border: int) -> int:
    """The QSS min-height (contents) that makes a button with this vertical padding and border
    width at least 2 * radius tall, so its rounding is never dropped."""
    return max(0, 2 * radius - 2 * pad_v - 2 * border)


def _load_palette(name: str) -> None:
    global CURRENT, BASE, SIDEBAR, PLOT, CARD, CARD_HOVER, FIELD, ACTIVE_TAB, NAV_ACTIVE
    global LINE, RULE, GUIDE, TEXT, SUBTEXT, MUTED, SIG_ACCENT, SIG_ACCENT_HOVER, SIG_ACCENT_PRESS
    global ON_ACCENT, SIG_MINT, SIG_WARN, SIG_BAD, HUE_TIMING, HUE_WORK, HUE_DISPLAY, HUE_MEMORY
    global HUE_RENDERER, HUE_STORAGE, OK_BG, OK_LINE, WARN_BG, WARN_LINE, RUN_BG, RUN_LINE
    global DANGER_BG, DANGER_LINE, DANGER_TEXT, DANGER_BUTTON, DANGER_BUTTON_HOVER, HOVER_BORDER
    global PINK, ORANGE, YELLOW, TEAL, PURPLE, GREEN, RED, ARROWS
    key = name if name in THEMES else "default"
    CURRENT = key
    p = THEMES[key]
    BASE, SIDEBAR, PLOT = p["BASE"], p["SIDEBAR"], p["PLOT"]
    CARD, CARD_HOVER, FIELD = p["CARD"], p["CARD_HOVER"], p["FIELD"]
    ACTIVE_TAB, NAV_ACTIVE = p["ACTIVE_TAB"], p["NAV_ACTIVE"]
    LINE, RULE, GUIDE = p["LINE"], p["RULE"], p["GUIDE"]
    TEXT, SUBTEXT, MUTED = p["TEXT"], p["SUBTEXT"], p["MUTED"]
    SIG_ACCENT, SIG_ACCENT_HOVER, SIG_ACCENT_PRESS = p["SIG_ACCENT"], p["SIG_ACCENT_HOVER"], p["SIG_ACCENT_PRESS"]
    ON_ACCENT = p["ON_ACCENT"]
    SIG_MINT, SIG_WARN, SIG_BAD = p["SIG_MINT"], p["SIG_WARN"], p["SIG_BAD"]
    HUE_TIMING, HUE_WORK, HUE_DISPLAY = SIG_ACCENT, SIG_MINT, p["HUE_DISPLAY"]
    HUE_MEMORY, HUE_RENDERER, HUE_STORAGE = p["HUE_MEMORY"], p["HUE_RENDERER"], p["HUE_STORAGE"]
    OK_BG, OK_LINE = p["OK_BG"], p["OK_LINE"]
    WARN_BG, WARN_LINE = p["WARN_BG"], p["WARN_LINE"]
    RUN_BG, RUN_LINE = p["RUN_BG"], p["RUN_LINE"]
    DANGER_BG, DANGER_LINE, DANGER_TEXT = p["DANGER_BG"], p["DANGER_LINE"], p["DANGER_TEXT"]
    DANGER_BUTTON, DANGER_BUTTON_HOVER, HOVER_BORDER = p["DANGER_BUTTON"], p["DANGER_BUTTON_HOVER"], p["HOVER_BORDER"]
    PINK, ORANGE, YELLOW, TEAL, PURPLE, GREEN, RED = SIG_ACCENT, SIG_WARN, SIG_WARN, SIG_ACCENT, HUE_DISPLAY, SIG_MINT, SIG_BAD
    ARROWS = {"down": (SUBTEXT, False), "down-hover": (TEXT, False), "down-off": (MUTED, False),
              "up": (SUBTEXT, True), "up-off": (MUTED, True)}


def build_stylesheet() -> str:
    return f"""
QWidget {{
    color: {TEXT};
    font-family: {FONT_SANS};
    font-size: 9.5pt;
    font-weight: 400;
}}
QMainWindow, QDialog, QWidget#content, QScrollArea, QScrollArea > QWidget > QWidget,
QStackedWidget, QTabWidget::pane {{
    background: {BASE};
}}
QToolTip {{
    background: {CARD};
    color: {TEXT};
    border: 1px solid {LINE};
    border-radius: 0px;
    padding: 4px 8px;
}}

/* Sidebar */
QFrame#sidebar {{
    background: {SIDEBAR};
    border-right: 1px solid {RULE};
}}
QLabel#appName {{
    font-size: 13.5pt;
    font-weight: 700;
    color: {TEXT};
    letter-spacing: -0.2px;
}}
QLabel#appTag {{
    color: {SIG_ACCENT if CURRENT == 'vice' else MUTED};
    font-size: 8pt;
    font-weight: 700;
    letter-spacing: 2px;
}}
QListWidget#nav {{
    background: transparent;
    border: none;
    outline: none;
}}
QListWidget#nav::item {{
    color: {SUBTEXT};
    padding: 7px 10px;
    margin: 1px 0px;
    border-radius: 0px;
    border-left: 2px solid transparent;
}}
QListWidget#nav::item:disabled {{
    color: {MUTED};
    font-size: 8pt;
    font-weight: 700;
    letter-spacing: 1.2px;
    padding: 14px 10px 4px 10px;
    margin: 0px;
    border-left: none;
    background: transparent;
}}
QListWidget#nav::item:hover:!selected:enabled {{
    background: {CARD};
    color: {TEXT};
}}
QListWidget#nav::item:selected {{
    color: {TEXT};
    background: {NAV_ACTIVE};
    border-left: 2px solid {SIG_ACCENT};
    font-weight: 600;
}}
QToolButton#themeToggle {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 0px;
    padding: 3px;
    min-height: 0px;
}}
QToolButton#themeToggle:hover {{
    background: {CARD_HOVER};
    border-color: {LINE};
}}
QToolButton#themeToggle:checked {{
    background: {NAV_ACTIVE};
    border-color: {SIG_ACCENT};
}}
QToolButton#themeToggle::menu-indicator {{
    image: none;
    width: 0px;
}}

/* Header */
QFrame#header {{
    background: {BASE};
    border-bottom: 1px solid {RULE};
}}
QLabel#pageTitle {{
    font-size: 12.5pt;
    font-weight: 600;
    color: {TEXT};
}}
QLabel#pill {{
    border-radius: 0px;
    padding: 2px 9px;
    font-weight: 600;
    font-size: 8.5pt;
    letter-spacing: 0.4px;
}}
QLabel#pill[state="stopped"] {{ background: {FIELD}; color: {MUTED}; border: 1px solid {LINE}; }}
QLabel#pill[state="running"] {{ background: {RUN_BG}; color: {SIG_MINT if CURRENT == 'vice' else SIG_ACCENT}; border: 1px solid {RUN_LINE}; }}
QLabel#pill[state="busy"] {{ background: {WARN_BG}; color: {SIG_WARN}; border: 1px solid {WARN_LINE}; }}
QLabel#footer {{
    color: {MUTED};
    font-size: 9pt;
}}

/* Cards and rows */
QFrame#card, QGroupBox {{
    background: {CARD};
    border: 1px solid {RULE};
    border-radius: 0px;
}}
QGroupBox {{
    margin-top: 24px;
    padding: 12px 10px 10px 10px;
    font-size: 9.5pt;
    font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 2px;
    padding: 0 4px 6px 2px;
    color: {MUTED};
    font-weight: 700;
    font-size: 8.5pt;
    letter-spacing: 1px;
}}
QFrame#card QLabel, QGroupBox QLabel, QFrame#row, QFrame#row QLabel {{
    background: transparent;
}}
QFrame#row {{
    border: none;
    border-top: 1px solid {RULE};
    border-radius: 0px;
}}
QFrame#row[first="true"] {{
    border-top: none;
}}
QLabel#heroTitle {{
    font-size: 16pt;
    font-weight: 700;
    color: {TEXT};
    letter-spacing: -0.2px;
}}
QLabel#heading {{
    font-size: 9.5pt;
    font-weight: 700;
    color: {SUBTEXT};
    letter-spacing: 0.5px;
    padding-top: 4px;
}}
QLabel#rowTitle {{
    font-weight: 600;
    color: {TEXT};
}}
QLabel#subtitle, QLabel#rowSubtitle {{
    color: {SUBTEXT};
}}
QLabel#statValue {{
    font-weight: 700;
    font-size: 13pt;
    color: {TEXT};
}}
QLabel#statTitle {{
    color: {MUTED};
    font-size: 8.5pt;
    font-weight: 700;
    letter-spacing: 0.8px;
}}
QFrame#telemetryStrip {{
    border-top: 1px solid {RULE};
    background: transparent;
}}
QLabel#kpiHero {{
    font-size: 17pt;
    font-weight: 700;
    color: {TEXT};
    letter-spacing: -0.3px;
}}
QLabel#kpiValue {{
    font-size: 11.5pt;
    font-weight: 700;
    color: {TEXT};
}}
QLabel#kpiLabel {{
    font-size: 8pt;
    font-weight: 700;
    letter-spacing: 1px;
    color: {MUTED};
}}
QLabel#kpiUnit {{
    font-size: 8.5pt;
    font-weight: 600;
    color: {MUTED};
}}
QFrame#compareCard {{
    background: {PLOT};
    border: 1px solid {LINE};
    border-radius: 0px;
}}
QLabel#deltaGood {{
    color: {SIG_MINT};
    font-weight: 700;
}}
QLabel#deltaBad {{
    color: {SIG_BAD};
    font-weight: 700;
}}
QLabel#deltaFlat {{
    color: {MUTED};
    font-weight: 600;
}}
QLabel#alphaBadge {{
    color: {SIG_WARN};
    background: {WARN_BG};
    border: 1px solid {WARN_LINE};
    border-radius: 0px;
    padding: 2px 8px;
    font-weight: 600;
    font-size: 8.5pt;
}}
QFrame#danger {{
    background: {DANGER_BG};
    border: 1px solid {DANGER_LINE};
    border-left: 2px solid {SIG_BAD};
    border-radius: 0px;
}}
QFrame#danger QLabel {{
    background: transparent;
}}
QLabel#dangerTitle {{
    color: {DANGER_TEXT};
    font-weight: 600;
    font-size: 10pt;
}}
QLabel#dangerIcon {{
    color: {SIG_WARN};
    font-size: 20pt;
}}
QLabel#warn {{
    color: {SIG_WARN};
}}

/* Buttons */
QPushButton, QToolButton {{
    background: {FIELD};
    color: {TEXT};
    border: 1px solid {LINE};
    border-radius: 0px;
    padding: 6px 13px;
    min-height: {pill_min_height(BUTTON_RADIUS, 6, 1)}px;
    font-weight: 600;
}}
QPushButton:hover, QToolButton:hover {{
    background: {CARD_HOVER};
    border-color: {HOVER_BORDER};
}}
QPushButton:focus, QToolButton:focus {{
    border-color: {SIG_ACCENT};
}}
QPushButton:pressed, QToolButton:pressed {{
    background: {NAV_ACTIVE};
}}
QPushButton:checked {{
    background: {NAV_ACTIVE};
    border-color: {SIG_ACCENT};
    color: {TEXT};
}}
QPushButton:disabled, QToolButton:disabled {{
    color: {MUTED};
    background: {CARD};
    border-color: {RULE};
}}
QToolButton[popupMode="1"] {{
    padding-right: 32px;
}}
QToolButton::menu-button {{
    border: none;
    border-left: 1px solid {LINE};
    border-radius: 0px;
    width: 24px;
}}
QPushButton#primary {{
    background: {SIG_ACCENT};
    color: {ON_ACCENT};
    border: 1px solid {SIG_ACCENT};
    border-radius: 0px;
    padding: 9px 28px;
    min-height: {pill_min_height(PRIMARY_RADIUS, 9, 1)}px;
    font-size: 10.5pt;
    font-weight: 700;
}}
QPushButton#primary:hover {{
    background: {SIG_ACCENT_HOVER};
    border-color: {SIG_ACCENT_HOVER};
}}
QPushButton#primary:pressed {{
    background: {SIG_ACCENT_PRESS};
    border-color: {SIG_ACCENT_PRESS};
}}
QPushButton#primary:disabled {{
    background: {FIELD};
    border: 1px solid {RULE};
    color: {MUTED};
}}
QPushButton#stop {{
    border-radius: 0px;
    padding: 9px 20px;
    min-height: {pill_min_height(PRIMARY_RADIUS, 9, 1)}px;
}}
QPushButton#stop:disabled {{
    border: 1px solid {RULE};
    background: transparent;
}}
QPushButton#stop:enabled {{
    background: {DANGER_BG};
    border: 1px solid {SIG_BAD};
    color: {DANGER_TEXT};
}}
QPushButton#dangerButton {{
    background: {DANGER_BUTTON};
    color: {DANGER_TEXT};
    border: 1px solid {DANGER_LINE};
    border-radius: 0px;
    padding: 6px 16px;
    min-height: {pill_min_height(DANGER_RADIUS, 6, 1)}px;
}}
QPushButton#dangerButton:hover {{
    background: {DANGER_BUTTON_HOVER};
    border-color: {SIG_BAD};
}}

/* Inputs */
QComboBox, QLineEdit, QSpinBox {{
    background: {FIELD};
    color: {TEXT};
    border: 1px solid {LINE};
    border-radius: 0px;
    padding: 5px 10px;
    selection-background-color: {ACTIVE_TAB};
    selection-color: {TEXT};
}}
QComboBox:hover, QLineEdit:focus, QSpinBox:focus, QComboBox:focus {{
    border-color: {SIG_ACCENT};
}}
QComboBox:disabled {{
    color: {MUTED};
    background: {CARD};
    border-color: {RULE};
}}
QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: center right;
    border: none;
    width: 24px;
}}
QComboBox {{
    padding-right: 28px;
}}
QComboBox QAbstractItemView {{
    background: {CARD};
    color: {TEXT};
    border: 1px solid {LINE};
    selection-background-color: {ACTIVE_TAB};
    selection-color: {TEXT};
    outline: none;
}}
QPlainTextEdit, QTextEdit, QTreeWidget, QTableWidget, QListWidget {{
    background: {SIDEBAR};
    color: {TEXT};
    border: 1px solid {RULE};
    border-radius: 0px;
    selection-background-color: {ACTIVE_TAB};
    selection-color: {TEXT};
}}
QPlainTextEdit, QTextEdit {{
    font-family: {FONT_MONO};
}}
QHeaderView::section {{
    background: {CARD};
    color: {MUTED};
    border: none;
    border-bottom: 1px solid {RULE};
    padding: 5px 8px;
    font-size: 8.5pt;
    font-weight: 700;
}}
QTableCornerButton::section {{
    background: {CARD};
    border: none;
}}
QProgressBar {{
    background: {FIELD};
    border: 1px solid {RULE};
    border-radius: 0px;
    height: 6px;
    text-align: center;
    color: {TEXT};
}}
QProgressBar::chunk {{
    border-radius: 0px;
    background: {SIG_ACCENT};
}}
QCheckBox::indicator {{
    width: 15px;
    height: 15px;
    border-radius: 0px;
    border: 1px solid {LINE};
    background: {FIELD};
}}
QCheckBox::indicator:checked {{
    background: {SIG_ACCENT};
    border-color: {SIG_ACCENT};
}}

/* Settings sub-pages */
QTabWidget::pane {{
    border: none;
    top: 6px;
}}
QTabBar::tab {{
    background: transparent;
    color: {MUTED};
    border: none;
    border-bottom: 2px solid transparent;
    border-radius: 0px;
    padding: 6px 14px;
    margin: 0 4px 0 0;
    font-weight: 600;
}}
QTabBar::tab:selected {{
    background: {CARD};
    color: {TEXT};
    border-bottom: 2px solid {SIG_ACCENT};
}}
QTabBar::tab:hover:!selected {{
    color: {TEXT};
}}

/* Scroll bars */
QScrollBar:vertical {{
    background: transparent;
    width: 6px;
    margin: 0px;
}}
QScrollBar::handle:vertical {{
    background: {LINE};
    border-radius: 0px;
    min-height: 30px;
}}
QScrollBar::handle:vertical:hover {{
    background: {MUTED};
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 6px;
    margin: 0px;
}}
QScrollBar::handle:horizontal {{
    background: {LINE};
    border-radius: 0px;
    min-width: 30px;
}}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{
    background: none;
    border: none;
    width: 0;
    height: 0;
}}
QSplitter::handle {{
    background: {RULE};
}}
QMenu {{
    background: {CARD};
    border: 1px solid {LINE};
    border-radius: 0px;
    padding: 4px;
}}
QMenu::item {{
    padding: 6px 16px;
    border-radius: 0px;
}}
QMenu::item:selected {{
    background: {ACTIVE_TAB};
    color: {TEXT};
}}
QLabel a {{
    color: {SIG_MINT if CURRENT == 'vice' else SIG_ACCENT};
}}
"""


STYLE = build_stylesheet()
_ARROW_DIR: Path | None = None


def apply(app: QtWidgets.QApplication, name: str | None = None, force: bool = False) -> None:
    """The Fusion style with a dark palette and the stylesheet, once per application unless `force`."""
    if not force and name is None and app.property("nativ64_theme"):
        return
    if name is not None:
        _load_palette(name)
    global STYLE, _ARROW_DIR
    STYLE = build_stylesheet()
    app.setProperty("nativ64_theme", CURRENT)
    app.setStyle("Fusion")
    pal = QtGui.QPalette()
    roles = QtGui.QPalette.ColorRole
    for role, color in ((roles.Window, BASE), (roles.WindowText, TEXT), (roles.Base, SIDEBAR),
                        (roles.AlternateBase, CARD), (roles.Text, TEXT), (roles.Button, FIELD),
                        (roles.ButtonText, TEXT), (roles.ToolTipBase, CARD), (roles.ToolTipText, TEXT),
                        (roles.Highlight, ACTIVE_TAB), (roles.HighlightedText, TEXT), (roles.Link, SIG_ACCENT),
                        (roles.PlaceholderText, MUTED), (roles.BrightText, SIG_WARN)):
        pal.setColor(role, QtGui.QColor(color))
    for role in (roles.Text, roles.WindowText, roles.ButtonText):
        pal.setColor(QtGui.QPalette.ColorGroup.Disabled, role, QtGui.QColor(MUTED))
    app.setPalette(pal)
    if _ARROW_DIR is None:
        _ARROW_DIR = Path(tempfile.mkdtemp(prefix="nativ64-launcher-"))
        atexit.register(shutil.rmtree, _ARROW_DIR, True)
    app.setStyleSheet(STYLE + arrow_style(arrow_images(_ARROW_DIR)))


def set_theme(app: QtWidgets.QApplication, name: str) -> str:
    """Switch active palette ('default' or 'vice') and reapply styles immediately."""
    apply(app, name=name, force=True)
    return CURRENT


ARROWS = {"down": (SUBTEXT, False), "down-hover": (TEXT, False), "down-off": (MUTED, False),
          "up": (SUBTEXT, True), "up-off": (MUTED, True)}

_CHEVRON_PATHS = {
    False: '<path d="m6 9 6 6 6-6" />',
    True: '<path d="m18 15-6-6-6 6" />',
}

# Lucide SVG path definitions (24x24 viewBox, ISC license) rendered via QtSvg for crisp HiDPI UI icons.
_SVG_ICONS: dict[str, str] = {
    "play": '<polygon points="6 4 20 12 6 20 6 4" />',
    "gear": (
        '<path d="M10 5H3" /><path d="M12 19H3" /><path d="M14 3v4" /><path d="M16 17v4" />'
        '<path d="M21 12h-9" /><path d="M21 19h-5" /><path d="M21 5h-7" />'
        '<path d="M8 10v4" /><path d="M8 12H3" />'
    ),
    "package": (
        '<path d="M12 22V12" /><path d="m3 7 9 5 9-5" /><path d="m7.5 4.27 9 5.15" />'
        '<polygon points="12 2 21 7 21 17 12 22 3 17 3 7 12 2" />'
    ),
    "refresh": (
        '<path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8" /><path d="M21 3v5h-5" />'
        '<path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16" /><path d="M8 16H3v5" />'
    ),
    "clock": '<circle cx="12" cy="12" r="9.5" /><path d="M12 6.5V12l3.8 2" />',
    "chart": (
        '<path d="M22 12h-2.5l-2 7.5L13.8 4.5 9.2 19.5 6.8 12H2" />'
    ),
    "chip": (
        '<path d="M12 20v2" /><path d="M12 2v2" /><path d="M17 20v2" /><path d="M17 2v2" />'
        '<path d="M2 12h2" /><path d="M2 17h2" /><path d="M2 7h2" />'
        '<path d="M20 12h2" /><path d="M20 17h2" /><path d="M20 7h2" />'
        '<path d="M7 20v2" /><path d="M7 2v2" />'
        '<rect x="4" y="4" width="16" height="16" /><rect x="8.5" y="8.5" width="7" height="7" />'
    ),
    "layers": (
        '<polygon points="12 2 22 7 12 12 2 7 12 2" />'
        '<polyline points="2 12 12 17 22 12" />'
        '<polyline points="2 17 12 22 22 17" />'
    ),
    "save": (
        '<path d="M10 16h.01" /><path d="M6 16h.01" /><path d="M21 12H3" />'
        '<polygon points="5 4 19 4 22 12 22 20 2 20 2 12 5 4" />'
    ),
    "folder": '<polygon points="2 4 9.5 4 11.5 7 22 7 22 20 2 20 2 4" />',
    "script": '<path d="M12 19h8" /><polyline points="4 17 10 11 4 5" />',
    "help": (
        '<circle cx="12" cy="12" r="9.5" />'
        '<path d="M9.2 9.2a3 2.5 0 0 1 5.6.3c0 1.8-2 2.2-2.8 3.5" />'
        '<path d="M12 17h.01" />'
    ),
    "alert": (
        '<polygon points="12 3 22 20 2 20 12 3" />'
        '<path d="M12 9v4.5" /><path d="M12 17h.01" />'
    ),
    "puzzle": (
        '<path d="M15.39 4.39a1 1 0 0 0 1.68-.474 2.5 2.5 0 1 1 3.014 3.015 1 1 0 0 0-.474 1.68l1.683 1.682a2.414 '
        '2.414 0 0 1 0 3.414L19.61 15.39a1 1 0 0 1-1.68-.474 2.5 2.5 0 1 0-3.014 3.015 1 1 0 0 1 .474 1.68l-1.683 '
        '1.682a2.414 2.414 0 0 1-3.414 0L8.61 19.61a1 1 0 0 0-1.68.474 2.5 2.5 0 1 1-3.014-3.015 1 1 0 0 0 '
        '.474-1.68l-1.683-1.682a2.414 2.414 0 0 1 0-3.414L4.39 8.61a1 1 0 0 1 1.68.474 2.5 2.5 0 1 0 3.014-3.015 '
        '1 1 0 0 1-.474-1.68l1.683-1.682a2.414 2.414 0 0 1 3.414 0z" />'
    ),
    "brush": (
        '<path d="m11 10 3 3" />'
        '<path d="M6.5 21A3.5 3.5 0 1 0 3 17.5a2.62 2.62 0 0 1-.708 1.792A1 1 0 0 0 3 21z" />'
        '<path d="M9.969 17.031 21.378 5.624a1 1 0 0 0-3.002-3.002L6.967 14.031" />'
    ),
}


def _render_svg_pixmap(svg_body: str, color: str, width: int, height: int,
                       viewbox: str = "0 0 24 24", stroke_width: float = 1.8) -> QtGui.QPixmap:
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{viewbox}" '
        f'fill="none" stroke="{color}" stroke-width="{stroke_width}" '
        f'stroke-linecap="square" stroke-linejoin="miter">{svg_body}</svg>'
    ).encode("utf-8")
    pix = QtGui.QPixmap(width, height)
    pix.fill(Qt.GlobalColor.transparent)
    if QtSvg is None:
        return pix
    renderer = QtSvg.QSvgRenderer(svg)
    p = QtGui.QPainter(pix)
    renderer.render(p)
    p.end()
    return pix


def arrow_images(folder: Path | None = None) -> dict[str, str]:
    """Renders the Lucide chevron SVGs for dropdowns and spin boxes at 1x and 2x (Qt picks
    the @2x file on HiDPI screens), and returns each name's path."""
    if folder is None:
        folder = Path(tempfile.mkdtemp(prefix="nativ64-launcher-"))
        atexit.register(shutil.rmtree, folder, True)
    out = {}
    for name, (color, up) in ARROWS.items():
        for scale, suffix in ((1, ""), (2, "@2x")):
            pix = _render_svg_pixmap(_CHEVRON_PATHS[up], color, 12 * scale, 8 * scale,
                                     viewbox="3 5 18 12", stroke_width=2.1)
            pix.save(str(folder / f"{name}{suffix}.png"))
        out[name] = (folder / f"{name}.png").as_posix()
    return out


def arrow_style(img: dict[str, str]) -> str:
    """The rules that put the drawn chevrons on combo boxes and spin boxes. Styling ::drop-down
    turns off the arrow Qt would draw itself, so without these the boxes show none."""
    return f"""
QComboBox::down-arrow {{ image: url("{img['down']}"); width: 12px; height: 8px; }}
QComboBox::down-arrow:hover, QComboBox::down-arrow:on {{ image: url("{img['down-hover']}"); }}
QComboBox::down-arrow:disabled {{ image: url("{img['down-off']}"); }}
QSpinBox::up-button, QSpinBox::down-button {{ border: none; width: 20px; }}
QSpinBox::up-arrow {{ image: url("{img['up']}"); width: 12px; height: 8px; }}
QSpinBox::down-arrow {{ image: url("{img['down']}"); width: 12px; height: 8px; }}
QSpinBox::up-arrow:disabled {{ image: url("{img['up-off']}"); }}
QSpinBox::down-arrow:disabled {{ image: url("{img['down-off']}"); }}
QToolButton::menu-arrow {{ image: url("{img['down']}"); width: 12px; height: 8px; }}
QToolButton::menu-arrow:disabled {{ image: url("{img['down-off']}"); }}
"""


def polish(widget: QtWidgets.QWidget) -> None:
    """Re-reads the stylesheet after a dynamic property changed."""
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def icon(kind: str, color: str, size: int = 36) -> QtGui.QIcon:
    """A sharp Lucide SVG icon rendered in one colour at 1x and 2x resolutions."""
    body = _SVG_ICONS.get(kind, "")
    out = QtGui.QIcon()
    for scale in (1, 2):
        pix = _render_svg_pixmap(body, color, size * scale, size * scale)
        pix.setDevicePixelRatio(scale)
        out.addPixmap(pix, QtGui.QIcon.Mode.Normal)
        out.addPixmap(pix, QtGui.QIcon.Mode.Selected)
    return out


def label(text: str = "", name: str = "", cls=QtWidgets.QLabel, wrap: bool = False) -> QtWidgets.QLabel:
    w = cls(text)
    if name:
        w.setObjectName(name)
    w.setWordWrap(wrap)
    return w


class Card(QtWidgets.QFrame):
    """A rounded panel; `name` "danger" makes it the red warning card."""

    def __init__(self, name: str = "card"):
        super().__init__()
        self.setObjectName(name)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)


class ListCard(Card):
    """Rows of title and subtitle on the left and controls on the right, with a line between rows."""

    def __init__(self):
        super().__init__()
        self.rows = QtWidgets.QVBoxLayout(self)
        self.rows.setContentsMargins(0, 2, 0, 2)
        self.rows.setSpacing(0)

    def add_row(self, title, subtitle: QtWidgets.QWidget | None = None,
                *controls: QtWidgets.QWidget) -> QtWidgets.QFrame:
        row = QtWidgets.QFrame()
        row.setObjectName("row")
        row.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        row.setProperty("first", self.rows.count() == 0)
        h = QtWidgets.QHBoxLayout(row)
        h.setContentsMargins(18, 10, 14, 10)
        h.setSpacing(10)
        text = QtWidgets.QVBoxLayout()
        text.setSpacing(2)
        if isinstance(title, str):
            title = label(title, "rowTitle")
        text.addWidget(title)
        if subtitle is not None:
            subtitle.setObjectName(subtitle.objectName() or "rowSubtitle")
            text.addWidget(subtitle)
        h.addLayout(text, 1)
        for c in controls:
            if isinstance(c, QtWidgets.QLayout):
                h.addLayout(c)
            else:
                h.addWidget(c, 0, Qt.AlignmentFlag.AlignVCenter)
        self.rows.addWidget(row)
        return row


class SideNav(QtWidgets.QStackedWidget):
    """The pages, chosen from a sidebar list grouped under headings. It answers the calls the
    launcher made of its old tab widget (addTab, tabText, indexOf, setCurrentWidget...)."""

    def __init__(self):
        super().__init__()
        self.nav = QtWidgets.QListWidget()
        self.nav.setObjectName("nav")
        self.nav.setIconSize(QtCore.QSize(18, 18))
        self.nav.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.nav.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.nav.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._names: list[str] = []
        self._rows: list[int] = []
        self.nav.currentRowChanged.connect(self._row_changed)
        self.currentChanged.connect(self._page_changed)

    def add_group(self, title: str) -> None:
        item = QtWidgets.QListWidgetItem(title)
        item.setFlags(Qt.ItemFlag.NoItemFlags)
        self.nav.addItem(item)

    def addTab(self, page: QtWidgets.QWidget, name: str, icon: QtGui.QIcon | None = None) -> int:
        index = self.addWidget(page)
        lay = page.layout()
        if lay is not None and not page.property("ownMargins") and lay.contentsMargins().left() < 20:
            lay.setContentsMargins(28, 16, 28, 10)
        item = QtWidgets.QListWidgetItem(icon or QtGui.QIcon(), name)
        self.nav.addItem(item)
        self._names.append(name)
        self._rows.append(self.nav.count() - 1)
        if index == 0:
            self.nav.setCurrentRow(self._rows[0])
        return index

    def tabText(self, index: int) -> str:
        return self._names[index]

    def setTabVisible(self, page: QtWidgets.QWidget, visible: bool) -> None:
        """Shows or hides a page's entry; a hidden page shown goes back to the first."""
        index = self.indexOf(page)
        if index < 0:
            return
        self.nav.item(self._rows[index]).setHidden(not visible)
        if not visible and self.currentIndex() == index:
            self.setCurrentIndex(0)

    def isTabVisible(self, page: QtWidgets.QWidget) -> bool:
        index = self.indexOf(page)
        return index >= 0 and not self.nav.item(self._rows[index]).isHidden()

    def setCurrentIndex(self, index: int) -> None:
        super().setCurrentIndex(index)

    def _row_changed(self, row: int) -> None:
        if row in self._rows:
            self.setCurrentIndex(self._rows.index(row))

    def _page_changed(self, index: int) -> None:
        if 0 <= index < len(self._rows) and self.nav.currentRow() != self._rows[index]:
            self.nav.setCurrentRow(self._rows[index])


class Pill(QtWidgets.QLabel):
    """The run state in the header: stopped, running or busy."""

    def __init__(self):
        super().__init__("Stopped")
        self.setObjectName("pill")
        self.show_state("Stopped", "stopped")

    def show_state(self, text: str, state: str) -> None:
        if self.text() == text and self.property("state") == state:
            return
        self.setText(text)
        self.setProperty("state", state)
        polish(self)
