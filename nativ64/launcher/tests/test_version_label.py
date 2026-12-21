"""The release a run names for vkx's performance overlay (NATIV64_VERSION)."""
from __future__ import annotations

import subprocess
import unittest
from pathlib import Path
from unittest import mock

from nativ64_launcher import __version__, compose as comp, core


def answers(*results):
    it = iter(results)

    def run(cmd, **_):
        code, out = next(it)
        return subprocess.CompletedProcess(cmd, code, stdout=out, stderr="")
    return run


class VersionLabel(unittest.TestCase):
    def setUp(self):
        core.version_label.cache_clear()
        self.addCleanup(core.version_label.cache_clear)

    def test_a_package_names_the_release(self):
        with mock.patch.object(core.subprocess, "run", side_effect=OSError("no git")):
            self.assertEqual(core.version_label(), __version__)

    def test_a_checkout_adds_its_commit(self):
        with mock.patch.object(core.subprocess, "run", answers((0, "__init__.py\n"), (0, "a7b3c9f\n"))):
            self.assertEqual(core.version_label(), f"{__version__}+a7b3c9f")

    def test_an_unrelated_repository_around_the_package_is_ignored(self):
        with mock.patch.object(core.subprocess, "run", answers((1, ""), (0, "a7b3c9f\n"))):
            self.assertEqual(core.version_label(), __version__)

    def test_odd_git_output_is_not_passed_on(self):
        with mock.patch.object(core.subprocess, "run", answers((0, "__init__.py\n"), (0, "fatal: $(x)\n"))):
            self.assertEqual(core.version_label(), __version__)

    def test_a_run_sets_it_even_when_unset_by_extra_variables(self):
        c = comp.Composed(run_dir=comp.RUN_DIR)
        c.unset.append("NATIV64_VERSION")
        with mock.patch.object(core, "version_label", return_value="1.7.1+a7b3c9f"):
            core.run_header(c, Path("/x/nativ64-run"), "test")
        self.assertEqual(c.set["NATIV64_VERSION"], "1.7.1+a7b3c9f")
        self.assertNotIn("NATIV64_VERSION", c.unset)


if __name__ == "__main__":
    unittest.main()
