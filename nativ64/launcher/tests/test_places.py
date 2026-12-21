"""--places and --camera-points: the saved places and camera points of the game as Lua lines or JSON, and the folder of the shipped scripts in the run's
environment. Nothing here starts the title."""

import io
import json
import math
import unittest
from pathlib import Path

import test_console

from nativ64_launcher import cli, paths, places, scripts
from helpers import TempHome

# The file as the game writes it: exponent form, heading in radians. Place 3 has no heading.
SAMPLE = (
    "next=5\n"
    "1=-5.2716e3,1.3592e2,2.06e0,3.2708e0\n"
    "2=-9.4854e2,-1.45319e3,3e0,0e0\n"
    "4=1.5e1,-2.5e-1,-0e0\n"
)


class Cli(TempHome):
    def run_cli(self, *args) -> tuple[int, str, str]:
        core, _ = self.core()
        out, err = io.StringIO(), io.StringIO()
        code = cli.main(list(args), core=core, out=out, err=err)
        return code, out.getvalue(), err.getvalue()


class Places(Cli):
    def file(self, text: str | bytes) -> Path:
        path = places.places_file(self.paths)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text if isinstance(text, bytes) else text.encode())
        return path

    def test_the_file_is_in_the_state_folder_of_the_game(self):
        self.assertEqual(places.places_file(self.paths), self.home / ".local/state/nativ64-launcher/cheats-bookmarks.ini")

    def test_lua_lines_have_the_form_of_the_shipped_route(self):
        self.file(SAMPLE)
        code, out, err = self.run_cli("--places")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out, (
            '{ name = "place1", x = -5271.6, y = 135.92, z = 2.06, heading = 187.4 },\n'
            '{ name = "place2", x = -948.54, y = -1453.19, z = 3, heading = 0 },\n'
            '{ name = "place4", x = 15, y = -0.25, z = 0 },\n'))
        self.assertEqual(self.run_cli("--places", "lua")[1], out)

    def test_json_has_the_heading_in_degrees(self):
        self.file(SAMPLE)
        code, out, _ = self.run_cli("--places", "json")
        self.assertEqual(code, 0)
        got = json.loads(out)
        self.assertEqual([p["id"] for p in got], [1, 2, 4])
        self.assertEqual(got[0], {"id": 1, "x": -5271.6, "y": 135.92, "z": 2.06, "heading": 187.4})
        self.assertIsNone(got[2]["heading"])
        self.assertEqual(got[2]["z"], 0)

    def test_the_heading_is_the_degrees_of_the_radians(self):
        got = places.parse("next=2\n1=0e0,0e0,0e0,1.5707964e0\n")
        self.assertAlmostEqual(got[0]["heading"], 90.0, places=4)
        edge = places.parse(f"next=2\n1=0e0,0e0,0e0,{math.tau!r}\n")
        self.assertEqual(edge[0]["heading"], 0.0, "360 degrees is 0: the game takes headings below 360")

    def test_no_place_in_the_file(self):
        self.file("next=1\n")
        self.assertEqual(self.run_cli("--places"), (0, "", "the places file holds no place\n"))
        self.assertEqual(self.run_cli("--places", "json")[:2], (0, "[]\n"))

    def test_a_missing_file_is_named_and_gives_code_1(self):
        code, out, err = self.run_cli("--places")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("no places file", err)

    def test_a_broken_file_is_named_and_never_changed(self):
        broken = ["", "x=1\n", "next=0\n", "next=3\n1=1e0,2e0\n", "next=3\n1=1e0,2e0,zz\n", "next=3\n2=0e0,0e0,0e0\n1=0e0,0e0,0e0\n",
                  "next=2\n2=0e0,0e0,0e0\n", "next=2\n1=0e0,0e0,0e0,7e0\n", "next=2\n1=inf,0e0,0e0\n",
                  "next=2\n1=0e0,0e0,0e0,0e0,0e0\n", b"next=2\n\xff\n", b"next=1\n" + b"#" * places.BYTES]
        for text in broken:
            with self.subTest(text=text[:30]):
                path = self.file(text)
                before = path.read_bytes()
                code, out, err = self.run_cli("--places")
                self.assertEqual((code, out), (1, ""))
                self.assertIn("the file is broken and was not changed", err)
                self.assertEqual(path.read_bytes(), before)
                self.assertEqual([p.name for p in path.parent.iterdir()], [path.name], "no other file is written")

    def test_more_than_the_limit_is_broken(self):
        text = f"next={places.LIMIT + 2}\n" + "".join(f"{i}=0e0,0e0,0e0\n" for i in range(1, places.LIMIT + 2))
        with self.assertRaises(places.PlacesError):
            places.parse(text)

    def test_places_is_one_action(self):
        with self.assertRaises(SystemExit):
            cli.main(["--places", "--print-env"])


# The camera points as the game writes them (hle/settings/camera_points.rs). Point 2 has no
# field of view.
POINTS = (
    "next=4\n"
    "1=1.5e0,-2e0,3.0126e1,-1e1,0e0,2.705e2,4.5e1\n"
    "3=4e0,5e0,6e0,0e0,0e0,9e1\n"
)


class CameraPoints(Cli):
    def file(self, text: str | bytes) -> Path:
        path = places.points_file(self.paths)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text if isinstance(text, bytes) else text.encode())
        return path

    def test_the_file_is_beside_the_places_file(self):
        self.assertEqual(places.points_file(self.paths), places.places_file(self.paths).with_name("camera-points.ini"))

    def test_lua_lines_are_the_point_list_of_camera_path(self):
        self.file(POINTS)
        code, out, err = self.run_cli("--camera-points")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out, (
            "{ at = vector3(1.5, -2, 30.13), rot = vector3(-10, 0, 270.5), fov = 45 }, -- point 1\n"
            "{ at = vector3(4, 5, 6), rot = vector3(0, 0, 90) }, -- point 3\n"))
        self.assertEqual(self.run_cli("--camera-points", "lua")[1], out)

    def test_json_lists_position_rotation_and_field_of_view(self):
        self.file(POINTS)
        code, out, _ = self.run_cli("--camera-points", "json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), [{"id": 1, "at": [1.5, -2, 30.13], "rot": [-10, 0, 270.5], "fov": 45},
                                           {"id": 3, "at": [4, 5, 6], "rot": [0, 0, 90], "fov": None}])

    def test_a_missing_or_empty_file(self):
        code, out, err = self.run_cli("--camera-points")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("no camera points file", err)
        self.file("next=1\n")
        self.assertEqual(self.run_cli("--camera-points"), (0, "", "the camera points file holds no point\n"))

    def test_a_broken_file_is_named_and_never_changed(self):
        for text in ["next=2\n1=0e0,0e0,0e0\n", "next=2\n1=0e0,0e0,0e0,0e0,0e0,0e0,0e0\n", "next=2\n1=0e0,0e0,0e0,0e0,0e0,nan\n",
                     "next=2\n1=0e0,0e0,0e0,0e0,0e0,0e0,1e0,2e0\n", "next=1\n1=0e0,0e0,0e0,0e0,0e0,0e0\n"]:
            with self.subTest(text=text):
                path = self.file(text)
                code, out, err = self.run_cli("--camera-points")
                self.assertEqual((code, out), (1, ""))
                self.assertIn("the file is broken and was not changed", err)
                self.assertEqual(path.read_text(), text)

    def test_camera_points_is_one_action(self):
        with self.assertRaises(SystemExit):
            cli.main(["--camera-points", "--places"])


class ScriptsFolder(test_console.Console):
    def test_a_run_gets_the_folder_of_the_shipped_scripts(self):
        _, rec = self.play("FAKE_MODE=console", script_console=False)
        env = (Path(rec.dir) / "run.env").read_text(encoding="utf-8")
        self.assertIn(f"{paths.SCRIPTS_VAR}={paths.SHIPPED_SCRIPTS}\n", env)
        self.assertTrue(paths.SHIPPED_SCRIPTS.joinpath("five_places.lua").is_file())

    def test_an_extra_line_of_the_user_stays(self):
        _, rec = self.play(f"FAKE_MODE=console {paths.SCRIPTS_VAR}=/elsewhere", script_console=False)
        env = (Path(rec.dir) / "run.env").read_text(encoding="utf-8")
        self.assertIn(f"{paths.SCRIPTS_VAR}=/elsewhere\n", env)
        self.assertNotIn(str(paths.SHIPPED_SCRIPTS), env)


if __name__ == "__main__":
    unittest.main()
