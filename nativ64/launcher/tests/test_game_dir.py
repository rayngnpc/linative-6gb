"""The game-folder picker's config writer and the bundled DLSS feature-library path."""

from helpers import TempHome

from nativ64_launcher import paths as paths_mod
from nativ64_launcher.core import Core

RUN = "/RUN-DIR"


class WriteGameDir(TempHome):
    def test_writes_game_dir_and_keeps_other_keys(self):
        cfg = self.paths.config
        cfg.mkdir(parents=True, exist_ok=True)
        (cfg / "config.toml").write_text('card_nvidia = "RTX 4080"\nvkd3d_root = "/opt/vkd3d"\n')
        paths_mod.write_game_dir(cfg, "/games/the title")
        text = (cfg / "config.toml").read_text()
        self.assertIn('game_dir = "/games/the title"', text)
        self.assertIn('card_nvidia = "RTX 4080"', text)
        self.assertIn('vkd3d_root = "/opt/vkd3d"', text)
        p = paths_mod.load(self.env, drm=self.root / "drm", pci_ids=self.root / "pci.ids")
        self.assertEqual(str(p.game), "/games/the title")

    def test_creates_config_when_absent(self):
        self.assertFalse(self.paths.config.exists())
        paths_mod.write_game_dir(self.paths.config, "/games/g")
        p = paths_mod.load(self.env, drm=self.root / "drm", pci_ids=self.root / "pci.ids")
        self.assertEqual(str(p.game), "/games/g")


class BundledDlss(TempHome):
    def test_defaults_to_the_bundled_feature_dir(self):
        repo = self.fake_repo()
        bundled = repo.parent / "lib" / "dlss"
        bundled.mkdir(parents=True)
        core = Core(self.paths)
        self.assertEqual(core.compose(RUN).set["NATIV64_VKX_DLSS_PATH"], str(bundled))

    def test_an_extra_line_path_wins(self):
        repo = self.fake_repo()
        (repo.parent / "lib" / "dlss").mkdir(parents=True)
        core = Core(self.paths)
        core.store.set_many({}, extra="NATIV64_VKX_DLSS_PATH=/my/models")
        self.assertEqual(core.compose(RUN).set["NATIV64_VKX_DLSS_PATH"], "/my/models")

    def test_no_bundled_dir_leaves_it_unset(self):
        self.fake_repo()
        core = Core(self.paths)
        self.assertNotIn("NATIV64_VKX_DLSS_PATH", core.compose(RUN).set)
