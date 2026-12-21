"""Where things are: the game folder, the nativ64 checkout, and the XDG folders."""

from __future__ import annotations

import json
import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .cards import DetectedCards, detect_cards

APP = "nativ64-launcher"
CARDS = ("nvidia", "amd")
DRM = Path("/sys/class/drm")
PCI_IDS = (Path("/usr/share/hwdata/pci.ids"), Path("/usr/share/misc/pci.ids"), Path("/usr/share/pci.ids"))

LAUNCHER_DIR = Path(__file__).resolve().parent.parent  # nativ64/launcher
REPO_DIR = LAUNCHER_DIR.parent  # the nativ64 checkout
SHIPPED_SCRIPTS = Path(__file__).with_name("scripts")  # the example scripts
SCRIPTS_VAR = "NATIV64_SCRIPTS_DIR"  # tells the game the folder of the example scripts


def _pci_ids() -> Path:
    return next((p for p in PCI_IDS if p.is_file()), PCI_IDS[0])


def mask_user(text: str, home: str | os.PathLike | None = None) -> str:
    """`text` as the launcher shows it to people: the home folder is written `~`, and the
    user's name as a folder of any other path is written `user`. A log line or a path in a
    screenshot or a pasted log then does not carry the name. Only what is shown is changed:
    the files, the run's environment and what other programs read keep the real paths."""
    home = str(home or os.environ.get("HOME") or os.path.expanduser("~")).rstrip("/")
    name = os.path.basename(home)
    if not name:  # no home known, or "/"
        return text
    text = re.sub(re.escape(home) + r"(?![\w.-])", "~", text)
    return re.sub(r"(?<=/)" + re.escape(name) + r"(?![\w.-])", "user", text)


def _xdg(env: dict, name: str, home: Path, fallback: str) -> Path:
    value = env.get(name, "")
    return Path(value) if value and os.path.isabs(value) else home / fallback


# The runner, relative to the checkout or package (the name of its target folder stays as it was built).
RUNNER = Path("target/larp/release/nativ64-run")
# The drivers' shader caches' default folder in the state folder. Its name is older than vkx; it keeps it so
# that the caches players already have are found.
DRIVER_CACHES = "larp-cache"
SAVE_DIR_VAR = "NATIV64_SAVE_DIR"  # Maintenance > Folders > Saves (nativ64 paths::save_base_from)


def play_saves(env: dict, cwd: Path) -> Path:
    """Match the runtime's save base (paths::save_base_from): NATIV64_SAVE_DIR when absolute,
    else $XDG_DATA_HOME/nativ64, including relative paths in the child's cwd."""
    chosen = env.get(SAVE_DIR_VAR) or ""
    if os.path.isabs(chosen):
        return Path(chosen)
    data = env.get("XDG_DATA_HOME") or (Path(env["HOME"]) / ".local/share" if "HOME" in env else Path("."))
    return cwd / data / "nativ64"


@dataclass
class Paths:
    home: Path
    game: Path  # the game folder: run-native.sh and the title files
    repo: Path  # the nativ64 checkout
    config: Path  # ~/.config/nativ64-launcher
    state: Path  # ~/.local/state/nativ64-launcher (run folders and caches)
    data: Path  # ~/.local/share
    # The part of each card's Vulkan name that NATIV64_GPU gives (config.toml: card_<value>).
    cards: dict[str, str]
    detected: DetectedCards
    # The AMD card's PCI address for DRI_PRIME (config.toml: card_amd_pci); None: found in sysfs.
    card_amd_pci: str | None = None
    icd_dir: Path = Path("/usr/share/vulkan/icd.d")
    # Maintenance > Folders choices (folders.json); a missing key keeps the default.
    folders: dict[str, Path] = field(default_factory=dict)
    # The Mods page's VISE folder when mods are on (mods.json); None: no mods.
    vise: Path | None = None
    wear: list[str] = field(default_factory=list)  # PengVIn mods a run loads (mods.wear_mods)

    def card_name(self, card: str) -> str:
        """NATIV64_GPU for the Graphics card setting's value (an unknown value: NVIDIA's)."""
        return self.cards.get(card) or self.cards["nvidia"]

    @property
    def runs(self) -> Path:
        """Where run folders (nativ64-run-*) and log zips go: the state folder by default."""
        return self.folders.get("runs") or self.state

    @property
    def driver_caches(self) -> Path:
        """The folder holding the drivers' shader caches (nvidia-glcache, mesa-cache)."""
        return self.folders.get("drivers") or self.state / DRIVER_CACHES

    @property
    def own_state(self) -> Path:
        """The launcher's own state: summary cache and the current run."""
        return self.state / "launcher"

    @property
    def window_icon(self) -> Path:
        """The game window's icon as a PNG, written by the launcher's window at start."""
        return self.own_state / "window-icon.png"

    @property
    def victory_settings(self) -> Path:
        return self.state / "victory-settings.txt"

    @property
    def own_settings(self) -> Path:
        return self.config / "settings.json"

    @property
    def presets(self) -> Path:
        return self.config / "presets-vkx.json"

    @property
    def config_file(self) -> Path:
        return self.config / "config.toml"

    @property
    def run_native(self) -> Path:
        # The public tree's run script (NATIV64_RUN_TITLE, set by run.sh), else the game
        # folder's own run-native.sh.
        named = os.environ.get("NATIV64_RUN_TITLE", "")
        return Path(named) if named else self.game / "run-native.sh"

    @property
    def runner_binary(self) -> Path:
        """The nativ64-run the launcher starts, in its checkout's (or package's) target folder."""
        return self.repo / RUNNER

    @property
    def saves(self) -> Path:
        """The save folder: Maintenance > Folders > Saves, else the default."""
        return self.folders.get("saves") or self.default_saves

    @property
    def default_saves(self) -> Path:
        return self.data / "nativ64"

    @property
    def backups(self) -> Path:
        return self.saves / "backups"

    @property
    def checksums(self) -> Path:
        return self.state / "checksums" / "xbox-1.0.2.1.txt"

    @property
    def applications(self) -> Path:
        return self.data / "applications"


def system_cards(drm: Path = DRM, pci_ids: Path | None = None) -> DetectedCards:
    return detect_cards(drm, pci_ids or _pci_ids(),
                        amd_ids=Path("/usr/share/libdrm/amdgpu.ids") if drm == DRM else None,
                        nvidia_gpus=Path("/proc/driver/nvidia/gpus") if drm == DRM else None)


def load(env: dict | None = None, game: str | None = None, *,
         drm: Path = DRM, pci_ids: Path | None = None) -> Paths:
    """Paths from the environment, the config file, then the --game-dir option."""
    env = dict(os.environ if env is None else env)
    home = Path(env.get("HOME") or os.path.expanduser("~"))
    config = _xdg(env, "XDG_CONFIG_HOME", home, ".config") / APP
    detected = system_cards(drm, pci_ids)
    names = detected.names()
    for card in CARDS:
        names[card] = env.get(f"NATIV64_CARD_{card.upper()}", "").strip() or names[card]
    paths = Paths(
        detected=detected, cards=names,
        home=home,
        game=REPO_DIR.parent,
        repo=REPO_DIR,
        config=config,
        state=_xdg(env, "XDG_STATE_HOME", home, ".local/state") / APP,
        data=_xdg(env, "XDG_DATA_HOME", home, ".local/share"),
    )
    cfg_file = config / "config.toml"
    if cfg_file.is_file():
        with open(cfg_file, "rb") as f:
            cfg = tomllib.load(f)
        if cfg.get("game_dir"):
            paths.game = Path(os.path.expanduser(str(cfg["game_dir"])))
        for card in CARDS:
            if str(cfg.get(f"card_{card}", "")).strip():
                paths.cards[card] = str(cfg[f"card_{card}"]).strip()
        if str(cfg.get("card_amd_pci", "")).strip():
            paths.card_amd_pci = str(cfg["card_amd_pci"]).strip()
    if game:
        paths.game = Path(os.path.expanduser(game))
    from .folders import custom_folders
    paths.folders = custom_folders(config)
    from .mods import enabled_folder, mods_home, wear_mods
    paths.vise = enabled_folder(config, mods_home(paths.data))
    paths.wear = wear_mods(config)
    return paths


def write_game_dir(config: Path, game_dir: str) -> None:
    """Set game_dir in config.toml, keeping the file's other keys (cards and any key it does not know)."""
    cfg_path = config / "config.toml"
    cfg: dict = {}
    if cfg_path.is_file():
        with open(cfg_path, "rb") as f:
            cfg = tomllib.load(f)
    cfg["game_dir"] = game_dir
    config.mkdir(parents=True, exist_ok=True)
    # json.dumps gives a valid TOML basic string (same \" and \\ escapes).
    cfg_path.write_text("".join(f"{k} = {json.dumps(str(v))}\n" for k, v in cfg.items()), encoding="utf-8")
