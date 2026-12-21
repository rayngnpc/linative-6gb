# Scripting

Lua scripts can set the time and the weather, move the player, fly cameras along paths, thin out
traffic, read the pad and run benchmarks. When a script ends, fails or stops, the game undoes
its changes to the camera, the clock, the weather, the traffic and the player.

## In the game

Turn on **Settings > Sound and game > Cheats**. Then F10 has a **Cheats** page.

**Lua console** is its first row. Type a line of Lua and press Enter. The page shows your line,
what it printed and what it returned, or the error. The characters follow your keyboard layout.

- `help` lists the parts of the library.
- `help("world")` lists one part, `help("world.weather")` shows one function.
- Up and Down bring back earlier lines, Delete clears the output, Esc goes back.

Some lines to try:

```lua
return player.position()
world.time(22, 30)
world.weather("rain", { seconds = 20 })
notice("hello")
```

A console line runs in the script that started last, so its changes end with that script. The
pad cannot type.

**Scripts** lists the `.lua` files of your scripts folder, then the examples that come with the
launcher. Enter starts a file, or stops it while it runs. The page shows which scripts are
running, their last log lines and the last error. A file of yours hides an example with the same name.

**Freeroam camera** flies a free camera with the keyboard and mouse or a pad, and saves camera
points. **Camera points** plays the saved points as one path.

## From the command line

Start the game with a console, then send it scripts from a second terminal. The commands below
use `nativ64-launcher`. In the unpacked release folder, type `./run.sh` in its place. With the
AppImage, type the AppImage's file name.

```sh
nativ64-launcher --play --script-console
nativ64-launcher --script-start show.lua
```

| Option | What it does |
| --- | --- |
| `--script-start FILE` | Start a script. A running script of the same file ends first. |
| `--script-arg KEY=VALUE` | With `--script-start`: a start value in the script's table `args`. |
| `--script-stop [FILE]` | Stop one script, or all of them. |
| `--script-reload [FILE]` | Run the changed file again. |
| `--script-watch FILE` | Start the file again each time you save it. |
| `--script-status` | Which scripts run, and their last error. |
| `--script-log` | The log lines of the scripts. |
| `--lua 'LINE'` | Run one line, as the console does. |
| `--script-names FILE` | Give game functions names: one `name 0xID` per line. |

A bare file name is a file of the current folder, or else one of the examples.

## Writing a script

```lua
local here = player.position()
world.time(18, 30, { freeze = true })
camera.path{
    { at = here + vector3(-10, -10, 4), look = here },
    { at = here + vector3(10, -10, 8),  look = here },
}:play{ seconds = 8, easing = "smooth" }
```

The main chunk runs first. `CreateThread(function() ... end)` starts a thread, and `Wait(ms)`
pauses it for game milliseconds. A script ends when its threads end.

Up to 8 scripts from different files can run at the same time. The camera, the clock, the weather, the
traffic, the player and the input belong to the first script that changes them, until it ends.
Another script's change is an error that names the owner. A benchmark script runs alone.

Angles are degrees and distances are metres. A heading of 0 looks north and 90 looks west.

## The library

| Part | For |
| --- | --- |
| `player` | position, heading, ground, waypoint, teleport, look, turn, freeze, hide |
| `world` | time, freeze and release the clock, weather and blends, traffic |
| `camera` | cameras, paths, saved camera points |
| `road` | road nodes, and paths and laps along the roads |
| `input` | grab and read the pad and the keyboard |
| `bench` | measured sections and notes for benchmarks |
| Threads | `CreateThread`, `Wait`, `GetGameTimer`, `defer` |
| Screen | `notice` shows lines over the game |

The tables `ped`, `entity`, `vehicle`, `weapon`, `clock`, `geometry` and `easing`, and some
functions in `camera`, `player` and `world`, each call one game function by name, for example
`ped.is_dead(ped)`. Like `native`, their changes are not undone.

`help` in the console describes every function.

## Limits

- The scripts share 4 ms of each frame. Time a frame leaves unused is saved, up to 12 ms, for
  one slow frame. A script that takes more stops, and the error names its line.
- 64 MiB of memory, a 1 MiB file, and 1000 changes to undo per script.
- Scripts cannot read files or start programs. The library offers no online play, stats,
  unlocks, saves, missions or cutscenes.
- `native(id, ...)` calls a game function by its id. Its changes are not undone, and a later save
  can keep them.

## Your scripts folder

**Open scripts folder** below opens the folder for your `.lua` files. The Scripts row lists them
the next time it opens. **Open examples** shows the scripts that come with the launcher.
`show.lua` is a 100 s tour of the library, and `camera_path.lua` and `noon_view.lua` are short
ones to copy from.
