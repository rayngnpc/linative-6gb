# Scripting

A Lua 5.4 script steers a running single-player game: camera paths, time of day, weather,
player position and measured benchmark sections. The script calls the title's natives through
a small library with automatic undo, or directly by id.

## Quick start

The runner has the cargo feature `scripting` by default:

```
cargo build --locked --release -p nativ64-loader --bin nativ64-run --features vkx --target-dir target/larp
```

Start the game with a console, then run a script from a second terminal:

```
nativ64-launcher --play --script-console
nativ64-launcher --script-start show.lua
```

A bare file name is a file of the current folder, or else an example in
`launcher/nativ64_launcher/scripts/`. `show.lua` is a 100 s tour of the library. Other options:
`--lua 'LINE'` (one line, no waiting), `--script-reload`, `--script-stop`, `--script-status`,
`--script-log` and `--script-watch FILE` (start after each change). `--script-arg KEY=VALUE`
with `--script-start` gives the script a start value in its table `args`. For benchmarks see
`--bench-script` in [launcher.md](launcher.md), `five_places.lua` and `free_camera_tour.lua`.

## Several scripts

Scripts of different files run at the same time, at most 8. A start of a file whose script runs
replaces that script. A file that does not compile ends no running script. `--script-stop FILE`
stops one script, `--script-stop` all of them.

- Each script has its own globals, threads and undo list. Its end undoes only its changes.
- The scripts share the time limit per frame in equal parts.
- The camera, the clock, the weather, the traffic, the player, the frozen and hidden entities, the
  input and the benchmark events belong to one script at a time: the first one that changes them,
  until its changes are undone. A change by another script is an error that names the owner. The
  free camera fails with this error too. Calls of natives by id are not checked.
- All scripts share the saved camera points, the `notice` text and the reads of the input.
- With more than one script, the log lines start with the file name.
- `--lua` runs in the script that started or reloaded last, also after its end, and
  `--script-status` shows that one first.
- A benchmark script runs alone: its start ends the others.

## In the game

With the launcher switch Cheats (`NATIV64_CHEATS=1`), the Cheats page of the F10 menu has a row
Scripts. It lists the `*.lua` files of `~/.local/state/nativ64-launcher/scripts/`, then the
examples in the folder of `NATIV64_SCRIPTS_DIR`. A file of the user hides an example with the
same name. Enter starts a file, or stops it when it runs. The row Stop all scripts stops all. The
page shows which files run, the last log lines and the last error. It needs no `--script-console`.

The first row, Lua console, opens a console. Type a line on the keyboard (the characters
follow your keyboard layout), and Enter runs it as `--lua` does: in the script that started or
reloaded last, at the next script tick. The page shows the line, what it printed and its values, or the error. Up and
Down bring back earlier lines, Delete clears the output and Esc goes back. `help` lists the parts
of the library, `help("world")` one part and `help("world.weather")` one function, from the same
comments as `nativ64.meta.lua`. The launcher's About > Scripting page has a guide for players. The output and the
lines stay until the game closes. The pad cannot type.

The Bookmarks row shows the position and the heading of the player twice per second. The row
Go to coordinates takes `x, y [, z [, heading]]`, with commas or spaces between the numbers.
Without z, the player goes to the ground, as with the waypoint. Undo last teleport undoes it.

The row Freeroam camera starts `free_camera.lua`, ends a path of Camera points and closes the menu; its value reads start, or
running while the camera runs, and Enter then ends it. At the start the screen shows the controls
for 8 s: those of the pad or of the keyboard, after the device used last, or both before any use.
The row Camera points opens a page with Play the points as one path (from 2 points), Path
duration (Left and Right, 5 to 300 s) and the saved points. Enter on a point starts the freeroam
camera there. Delete or the pad's X removes a point after Enter confirms it. The build holds
`free_camera.lua` and `play_points.lua`; the Scripts row does not list them.

## Example

```lua
local here = player.position()
world.time(18, 30, { freeze = true })
world.weather("rain", { seconds = 6 }) -- a blend over 6 s
camera.path{
    { at = here + vector3(-10, -10, 4), look = here },
    { at = here + vector3(10, -10, 8),  look = here },
}:play{ seconds = 8, easing = "smooth" }
```

The engine undoes the changes when the script ends.

## Library

Angles are degrees and distances are metres. Heading 0 looks north and heading 90 looks west.
Each function has a full description in
[`nativ64.meta.lua`](../crates/nativ64-script/nativ64.meta.lua), which also gives editor help
for the Lua language server.

| Part | Functions |
| --- | --- |
| Threads | `CreateThread`, `Wait`, `GetGameTimer`, `defer` |
| Screen | `notice` shows lines over the game. |
| Start values | `args` holds `--script-arg KEY=VALUE`. |
| `player` | `position`, `heading`, `ground`, `waypoint`, `places`, `teleport`, `look`, `turn`, `freeze`, `hide` |
| `world` | `time`, `freeze_time`, `release_time`, `weather`, `traffic` |
| `camera` | `create`, `path`, `save_point`, `points`, `remove_point`, `math` |
| `road` | `node`, `path`, `loop`, `lap`, `math` |
| `input` | `grab`, `read`, `down`, `pressed`, `device`, `inverted` |
| `bench` | `measure`, `shot`, `note`, `settle` |
| Natives | `native(id, ...)` |
| Bindings | `ped`, `entity`, `weapon` and other tables: see [Bindings](#bindings) |

The sandbox has `coroutine`, `table`, `string`, `utf8` and `math`. It has no `io`, `os`,
`debug` or `require`.

## Undone at the end

When a script ends, fails or stops, the engine undoes in reverse order: camera and streaming
focus, clock, weather, freeze, hide, the input grab and the player position. A failed undo entry
is logged and the rest runs. Traffic factors end with the script. The engine does not undo
`player.look`, raw natives, saved camera points or the date. After a change of the player or the
world, for example a loaded save, the old position and the old clock are not restored.

A script does not end while a traffic factor is set. `world.traffic(nil)` ends the factor.

While the F10 menu or the Cheats page is open, `input` reads nothing. The mouse moves only
while the window has captured it. The examples `free_camera.lua` and `play_points.lua` fly a
camera, save points and play them as one path.

## Natives by id and name

`native(id, ...)` calls a native by its id. The engine checks each id against its catalogue and
refuses an unknown one with the reason. A raw call has no undo entry: use `defer`. See
`raw_native.lua`.

The catalogue (`crates/nativ64-title/src/tables/natives.rs`) belongs to one build of the title. For
another build, each handler that does not match is disabled, and the log names the count.

Many natives have names as [bindings](#bindings). To name another native, write a name file
with one `name 0xID` entry per line and load it with `--script-names FILE`. Each name becomes a
global Lua function. See `names.example.tsv` and `named_native.lua`.

## Bindings

A binding is a named Lua function that calls one native of the catalogue, for example
`entity.alpha(entity)` or `vehicle.has_door(vehicle, door)`. The tables belong to the title host:
each file `crates/nativ64-title/src/hle/cheats/script/lua/bindings/<table>.tsv` fills the Lua
table `<table>`, and the host hands them to the script engine. A host without tables gets no
bindings. If the library
already has a table with that name, such as `camera` or `player`, the bindings sit next to the
library functions in it. Otherwise the file makes a new table. `help("ped")` lists a table.

A binding checks how many arguments it got, then calls the native by its id. A wrong count or a
refused call raises an error that starts with the binding's name and points to the calling line.
A binding has no undo entry.

Angles come back in degrees, like everywhere else in the library. Rows with `degrees` in the
`convert` column multiply the returned float, or each part of the returned vector, by 180/pi. A
binding that returns an entity gives nil when there is none, because the title uses handle zero
for that.

Each row holds the name, id, argument cells, return cells, convert, argument names and one line
of description. The ids of the bindings live only in these files. If this build of the title does
not offer a binding's native, the binding is nil, and one log line at the first script start
gives the count and the names. Tests refuse a file named after a Lua standard table such as
`math`, a binding name that would replace a library function, and a row that does not match the
catalogue (same id and cells, code evidence, policy offered).

| Change | Edit in the file |
| --- | --- |
| New name | `name` |
| Other id | `id` |
| Other cells | `args` or `ret`, and `params`: one name per argument |
| Radians to degrees | `convert`: `degrees`, for the return `f` or `v+` |
| Other description | `doc`: one line, at most 100 characters |
| Native gone | delete the row |
| New table | a new file, and its line in `TABLES` in `lua/bindings.rs` beside the files |

After each edit, run `cargo test -p nativ64-title --features scripting the_definition_file_is_current`
with `NATIV64_UPDATE_DEFINITIONS=1`. It rewrites `nativ64.meta.lua` with the library and the
bindings.

## Limits

- 4 ms of processor time per tick for all threads. Unused time is saved, up to 12 ms, for one
  slow tick. A script that exceeds both stops, and the error names the line. Pattern functions
  stop inside a call. Another library call ends first: one call on many megabytes can exceed the
  limit once.
- Refused: `__gc` metatables, `<close>` variables, `collectgarbage` other than `collect`,
  `step`, `count` and `isrunning`, and a call of `table.move`, `insert`, `remove`, `concat` or
  `sort` on 4194304 elements or more. A `__gc` or `__close` can run with the time limit off. After
  the time limit, the message handler of `xpcall` does not run.
- `camera.save_point` and `camera.remove_point` write a file and wait for the next tick.
- 64 MiB of memory, 1000 undo entries, 1 MiB script file, 4096 bytes per
  `print` line and error text.
- `defer` functions share 16 ms when a script ends. After that the rest fail, and the undo
  entries of the own functions still run.
- The camera functions change only cameras that `cam_create` made in this session. Numbers that
  go to the game must be finite.
- A frame has no script tick when no script of the title calls the native that the tick uses. A
  moving camera keeps its pose in that frame. Paths follow the game time.
- `world.traffic(0)` stops new traffic only. Set it before a teleport for an empty street. One
  factor goes from 0 to 1. `world.traffic{ people = 2 }` doubles the people; vehicles go up
  to 1.
- `world.weather(name, { seconds = 20 })` blends over up to 3600 s of game time, and 0 sets the
  weather at once. The end of the script ends a running blend with the weather of before.
- The Lua library offers no online, stats, unlocks, saves, missions or cutscenes. A raw
  `native(id, ...)` call is checked only against the catalogue: it can change state that a later
  save keeps.
