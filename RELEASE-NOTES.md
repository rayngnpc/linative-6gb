# Release notes

## 1.8.6

### Fixes

- **A quick tap of Start or Select opens the pause menu and the map again** (#52). Since 1.8.0
  a tap shorter than the wait for the Start + Select chord, which opens the F10 settings menu,
  reached the game as a press and a release at the same moment, so the game never saw it. The
  PlayStation touchpad click, which presses Select, had the same problem. A tap now stays down
  long enough for the game to see it.
- **The pause map's cursor circle lines up with the map on ultrawide screens** (#54). With
  HUD placement on Automatic at an ultrawide resolution, the circle sat to the right of where
  Set Destination, Add Marker and the blips acted.
- **The hang watcher records where a frozen game is stuck** on distributions that only let a
  program's parent read its threads (#51). It used to write the thread list without the
  stacks there.

### Launcher

- **Clear Auto stats**, next to Auto's choices on the Play page, makes Auto forget what it
  learned from earlier sessions: the lighter preset after a session that ran short of video
  memory and the smaller render size from adaptive resolution. Your run logs stay.
- **The Play page says when diagnostics that slow the game down are on**, such as those of the
  RTX 30/40 diagnostics profile, and how to turn them off (#46).

### Mods

- **VISE 0.9.0.** New for scripts: weapon wheel items, custom phone contacts, stock text
  overrides and phone row watches. Not on Linux yet: the drawing API's gradients, clip
  rectangles and canvases, and VISE's texture plugin.
- **NSFWear 0.2.0** with a new tone panel. Its lip colour fix waits for Villain Wear 0.2.2.

### Logs

- While it rains in Live weather, the log records the rain's values once a minute (#43).

### Credits

Thanks to [deadkid15](https://git.gtahub.st/deadkid15) for the map cursor fix (PR #54), to
[letilav0](https://github.com/letilav0) for VISE 0.9.0, to [Villain-GH](https://github.com/Villain-GH)
for NSFWear 0.2.0, to [zexrox](https://github.com/zexrox) for vise-forge's vehicle add-on code in
VISE, to [lunarpolitiks](https://git.gtahub.st/lunarpolitiks) for the button report (#52), to
[Grimmvi](https://git.gtahub.st/Grimmvi) for the freeze report (#51), to
[sagaro](https://git.gtahub.st/sagaro) for the RTX 3090 report (#46), and to
[Tr3s](https://git.gtahub.st/Tr3s) for the rain report (#43) and the texture cache numbers (#27).

## 1.8.5

### Mods

**The launcher now includes [VISE](https://github.com/letilav0/VISE), a script extender, and the
mods built on it run on Linux.** Turn on **Mods** on the new Mods page, click **Add mod…** and
pick a Luau script, a Linux plugin (`.so`) or a mod's archive. The page lists what you added,
turns mods off and on, and removes them. Mods run inside the game with its access, so add only
mods you trust. Benchmarks and Prepare never load mods.

- **VISE is built from its source with our Linux port.** It covers VISE's Windows core,
  natives, game hooks and plugins. Scripts draw menus and HUD lines, read hotkeys and the
  controller, show pictures and play sounds through the game's sound output. They can use
  the game's own notices, alert pages, prompts, settings and pause menu rows, the phone, the
  map, the radio and pictures.
- **Insert opens VISE's menu**, a trainer with weather, weapons, vehicles, a free camera and
  more. On a controller, press RB and D-pad Left. Villain Wear uses the same buttons, so with
  both on, pick another pair in the menu's settings. Its settings are in `~/.local/share/VISE`.
  Not on Linux yet: Fast Run, the menu's click sounds, Chinese, Japanese and Korean text, and
  controller rumble.
- **` (the key left of 1) opens VISE's console**, where you can call the game's functions by
  name and read VISE's log. `vise-vfs` loads replacement game files from VISE's `mods` folder.
- **[Villain Wear](https://github.com/Villain-GH/Villain-Wear)**, a studio for outfits, hair,
  face and body, and its adult add-on [NSFWear](https://github.com/Villain-GH/NSFWear) are
  included too, built from their source. Pick them in the **Villain Wear** row. F5 opens the
  studio, or RB and then D-pad Left on a controller. **Download pictures** fetches the
  pictures of clothes and accessories from Villain Wear's asset repository. Without them the
  studio shows icons.
- A log zip of a run with mods holds the mod list and the end of VISE's log.

### Scripting

- **221 new Lua functions in 10 tables** (`ped`, `vehicle`, `entity`, `weapon`, `clock` and
  others), each calling one of the game's functions, for example `entity.alpha(entity)` or
  `vehicle.has_door(vehicle, door)`. `help("ped")` lists a table. `nativ64/docs/scripting.md`
  describes them.

### AMD Radeon

**Run Prepare once after updating on a Radeon card.** vkx's shader translator changed for
RADV.

- **Anti-Lag has four choices: On, Off, vkx's own pacer and the driver's.** On RADV, On uses
  vkx's pacer. Mesa's Anti-Lag never empties the queue's backlog, and vkx's pacer cut input to
  done from 23.8 to 16.9 ms in our device test. It also works with frame generation, so the
  row stays available there.
- Shaders run on 32-lane waves on RADV, where the driver's default is wider.
- vkx checks at start-up how the driver rounds half-precision packing and adds a 64-bit
  carry, and works around a Mesa 26.3 compiler bug that gets that carry wrong.
- Timed presents on Mesa no longer snap to the nearest refresh.
- New video memory blocks are touched before their first copy, which cut a 64 MiB upload
  from 37 to 8 ms on an RX 9070 XT.
- The performance overlay and the metrics show how much video memory the kernel moved out.
  **Advanced > Diagnostics** has two Radeon rows: memory steering (off) and the carry guard
  (on).

These changes come from studying PengVIn's Radeon work. We measured them on an RX 9070 XT but
haven't played long sessions with them yet. Please report what you see.

### Fixes

- **Crashes a few minutes into a game with a GPU hang, a lost device or an out-of-memory
  error are fixed** (#44, #48). The cached textures kept every one of their files open, and a
  full cache reached the open-file limit many desktops start programs with (1024). The game
  now raises its limit to the system's maximum and keeps at most 64 cached-texture files open.
  The Cached Textures page shows the limit. If the page shows it in orange, it also shows the
  two ways to raise it.
- **Cached textures survive a reboot on btrfs** (#50). The cache recognized the game's files
  partly by the disk's device number, which btrfs can change from one boot to the next, so
  the first run after a reboot deleted the whole cache. It now ignores the device number, and
  the first run of 1.8.5 converts a 1.8.0 cache instead of refilling it.
- **Closing the AppImage launcher during a run no longer crashes the game.** The game's files
  go away with the launcher, so the launcher now minimizes and says why.
- **Auto and Prepare use the card you picked** when a computer has two NVIDIA cards. They used
  to read the other card's facts.
- **On NVIDIA 620 drivers, the log zip holds the driver's kernel messages**, and the Play page
  says when a run met the driver's mapping bug, which can freeze the whole desktop.

### Launcher

- **A new look.** The launcher has flat, dark panels, one accent colour and new line icons.
  The brush button next to the version switches between three themes: Telemetry, GTA 6 Vice
  City and Amber Avionics. Right-click it for a menu.
- **The Play page shows the frame rate, frame time, median and play time** of the running
  game, or of the last run when nothing is running.
- **The Benchmark chart has a crosshair**, and with two runs selected it shows the change in
  average fps, 1% low and p99 frame time from the first to the second.
- **The launcher checks for a newer release when it starts** and says so on the Play page.

### Credits

Thanks to letilav0 for VISE, to Villain-GH for Villain Wear and NSFWear, to DES for the Lua
function tables, and to kaptan_gofret for the launcher's new look, the themes, the
Play page figures and the benchmark comparison (PR #49). Thanks to PengVIn for the Radeon work
vkx learned from, to R3tr0 for the crash report and the open-file test (#48), to lunarpolitiks
for the crash report (#44), to Tr3s for finding why the cached textures vanished after a
reboot (#50), and to the player who reported the card choice on a two-card computer.

## 1.8.0

### Lua scripting

**Lua scripts can set the time and the weather, move the player, fly cameras along paths, thin
out traffic, read the pad and run benchmarks.** When a script ends, fails or is stopped, the
game undoes its changes to the camera, the clock, the weather, the traffic and the player.

- **A Lua console in the F10 menu.** Turn on **Settings > Sound and game > Cheats**, open F10
  and go to the Cheats page. **Lua console** is its first row. Type a line such as
  `world.time(22, 30)` or `return player.position()` and press Enter. The page shows what the
  line printed and returned, or the error. Typing follows your keyboard layout. `help` lists
  the library, `help("world")` one part of it and `help("world.weather")` one function.
- **Scripts** on the same page starts and stops the `.lua` files in your scripts folder and the
  examples that come with the launcher. **Freeroam camera** flies a free camera with the
  keyboard and mouse or a pad and saves camera points, and **Camera points** plays them back as
  one path.
- **From a terminal**, start the game with `./run.sh --play --script-console`, then send it
  scripts from a second terminal with `./run.sh --script-start show.lua`. `--script-stop`,
  `--script-watch`, `--script-status`, `--script-log` and `--lua 'LINE'` stop, restart on save,
  report and run one line. With the AppImage, use its file name in place of `./run.sh`.
- **Up to 8 scripts can run at once.** Each script holds whichever of the camera, clock,
  weather, traffic, player and pad it changes, and a second script that asks for the same one
  gets an error. All scripts share 4 ms of each frame, and a script stuck in a loop is stopped.
- **The weather can change gradually.** `world.weather("rain", { seconds = 20 })` blends into
  rain over 20 seconds.
- **Benchmarks can follow a script.** `./run.sh --bench --bench-script five_places.lua` visits
  five places and measures each one standing still and turning.
- **Scripting** is a new page under **About** in the launcher. It explains the console, the
  command-line options and how to write a script, and it has buttons that open your scripts
  folder and the examples. The source tree's `nativ64/docs/scripting.md` describes the whole
  library.

### Cached textures

- **Runs keep the textures they unpack on disk.** The game ships its textures compressed and
  unpacks them while it plays. With **Cached textures** on, each run writes what it unpacked
  to a folder, and later runs read from that folder instead of unpacking again. The folder
  fills as you play. It stops at 200 GB, or when less than 10 GB of the disk is free.
- **Cached Textures** is a new page in the launcher's left-hand list. Auto turns it on for
  processors with 8 cores or fewer when the disk has 30 GB free. Your own choice on that page
  wins. You can move the folder under **Maintenance > Folders**.
- **Unpacking is faster.** nativ64 now unpacks with libdeflate. On a Ryzen 7 7800X3D that
  doubled the unpacking speed, from 415 to 831 MB/s. Two optional storage switches are on the
  Developer page: a RAM cache of unpacked reads and a low priority for the storage threads.

### Performance overlay

- **F9 starts with a bar across the top of the screen.** It now steps through off, bar, fps,
  frame and full.
- **With frame generation on, the rate the game renders always sits beside the rate you
  see**, at every level. The Frame Gen row shows only the amount and the technique.
- The panels are glass with no coloured line, a **Storage** section shows disk reads and the
  read cache, and the Full level uses two columns on short screens.

### Fixes

- **White shapes around the sun on GeForce RTX 30 cards are gone** (#40). NVIDIA's compiler on
  Ampere cards simplified one of vkx's number conversions away, so very bright values turned
  into infinity and the lens flare drew them as solid white. The new conversion doesn't depend
  on that step. It may also fix the coloured flashes in tire smoke on RTX 40 cards (#36):
  please tell us if you still see them.
- **Button prompts follow a PlayStation controller on every distribution** (#38). The labels
  were drawn with a font that Fedora and some other distributions keep in a different folder.
  When it wasn't found, the prompts stayed Xbox. nativ64 now carries its own copy of the font.
- **Stop in the launcher ends the game when you run the AppImage** (#37).
- **The game no longer stops after a long session when vkx meets character geometry it can't
  read** (#17). It builds that piece empty for one update instead.
- **Two sound fixes are now on by default.** One restores the game's music and most sound
  effects for players who heard none. The other decodes Opus sound on a thread of its own, as
  the console does. Both were switches you had to turn on. They stay on the Developer page if
  you need to turn them off.

### Launcher

- **Run Prepare once after updating.** vkx's shader translator changed, so the shader cache
  from 1.7.5 is rebuilt. The Play page says so.
- The game files check moved from its own page to a **Game files** box on **Maintenance >
  Folders**.
- For benchmarks, `--bench-turn` replaces `--bench-pan`, and `--bench-shots` is gone.

### Credits

Thanks to DES for Lua scripting, running several scripts at once, weather blends and the
faster unpacking with libdeflate, and to yanek for finding and fixing the white shapes around
the sun (#40, PR #42). Thanks to lunarpolitiks for the reports on button prompts (#38), the
Stop button (#37) and tire smoke (#36), and to Tr3s for the long-session logs (#17).

## 1.7.5

### Settings: Auto picks your graphics settings

**Press Play and the launcher chooses settings that fit your card.** Settings: Auto is the
new default on the Play page. It looks at your card's model, its video memory and your
screen, then sets the graphics preset, the upscaler, texture quality, a 60 fps cap and
adaptive resolution. The line under Settings says what it picked and for which card.

- **Under Auto, the Play page asks three things instead of a profile.** Resolution is the size
  the game draws at. Screen, the default, picks the largest size that fits the screen the
  launcher is on.
  Target is the frame rate you want to see, and Frame generation lists the amounts your card
  can run.
- **Auto upscales with XeSS and generates frames with ANR** wherever the package can run them.
  Those gave the best picture and pacing in our tests on Radeon and GeForce. Frame generation
  stays off until you pick an amount.
- **Cards with less video memory get lighter presets.** 8 GB cards and slower cards such as
  the RX 6700 XT get the Series S preset. GeForce RTX 30 cards with 12 GB or more, such as the
  RTX 3060 12 GB, get at least Medium. Slower cards draw at 1920x1080 at most and the window scales that up,
  so a 4K screen doesn't put a 4K load on an RTX 3060. On our RTX 3060 12 GB, Auto runs
  Medium with XeSS at about 20 fps in the benchmark scene, twice what Medium gave at 4K.
- **Adaptive resolution** measures how long the card takes for each frame during play. At the
  next start, the launcher renders at the size that held 60 fps for most of the last
  session. The game fixes its render size when it starts, so each change waits for the next
  start.
- **Auto learns how much your card's memory holds.** If video memory ran short for 10 seconds
  or more, the next start is one preset lighter, and the Play page says so. After a long
  session with 2 GB to spare, it goes one step back up.
- **Custom runs your own settings.** It starts from what Auto picked. Changing a graphics
  setting in Settings or in the F10 menu, or loading a profile, switches to Custom. If you
  already chose settings or loaded a profile in an older version, you start on Custom with
  everything as you left it.

### Fixes

- **vkx starts on NVIDIA 595 drivers** (#30). 1.7.1 fixed the first `ReBAR placement failed`
  stop, but on 595 a second buffer, the one vkx shares between its threads, can't live in
  ReBAR memory. vkx now checks which memory that buffer may use and puts it in system memory
  when ReBAR isn't allowed, as it already did on systems with a small BAR.
- **Putting on a diving suit while carrying a bag no longer stops the game after a while**
  (#23). The fix in 1.6.1 covered the first form of this stop. The second form, a stale
  piece of character geometry read while it was being swapped out, now builds that geometry
  empty for one update instead of stopping.
- **vkx leaves some video memory free for the driver** (#31). It keeps 384 MB free, or a
  sixteenth of the budget on smaller cards. The NVIDIA driver crashed in a long session on a 12 GB card when
  the game used its memory up to the last few megabytes. Buffers that don't fit under the
  new limit go to system memory instead.
- **The Low and Series S presets start.** They stopped half a second in, before the first
  frame. The game sized a menu memory pool for the Series X layout while drawing the Series S
  one. vkx now gives that pool the room it needs.
- **XeSS no longer crashes on PCs with an Intel GPU**, including the graphics built into many
  Intel CPUs. The XeSS library looked for Intel's driver through a Windows device list that
  nativ64 returned empty in a form the library misread. It now gets a clear "not found" and
  uses its own code.
- **Prepare says when the graphics driver can't run vkx** (#35). It used to stop with "the
  Vulkan device did not start". Now it names the driver and what it lacks, for example:
  "NVIDIA 580.95.05 does not have VK_EXT_descriptor_heap, which vkx needs. NVIDIA drivers
  from the 595 series have it." On Radeon it names Mesa RADV 26.2 or newer.

### Launcher

- **Run Prepare once after updating.** vkx's shader translator changed, so the shader cache
  from 1.7.1 is rebuilt. The Play page says so.
- **The F10 menu works from a controller** (#33). Press Start and View together to open or
  close it. The d-pad or left stick moves, LB and RB change the page, A is Enter and B is
  Escape. The game doesn't see these presses while the menu is open.
- **Hardware** is a new page under **Maintenance**. It shows what vkx sees on your card: its
  memory and budget, Resizable BAR, the queues vkx uses, the features it needs and the
  defaults the launcher and vkx apply to that card. With more than one graphics device, a list at the top
  picks which one to show, and the card Play uses is marked. **Copy report** puts it on the
  clipboard, and issue reports include it.
- **The performance overlay names the build, the card and the driver.** The version leads the
  footer, and at the Full level (F9) the Display section has a GPU row with the card and its
  driver version. A screenshot of the overlay now says what it ran on.
- **Benchmarks always show the performance overlay**, for that run only.
- The Play page row that holds Auto and Custom is now called **Settings**.

### Credits

Thanks to sagaro for the RTX 3090 report on driver 595 (#30), uesto for the diving suit logs
(#23), Tr3s for the long 12 GB session that showed the driver crash (#31), cantk0d for the
RTX 3070 reports (#18), bunnypig for asking for the F10 menu on a controller (#33) and
whale-food for the driver report (#35).

## 1.7.1

### larp is gone: vkx is the only engine

**We dropped larp to focus on improving our own engine, vkx.** vkx has been the default on
Radeon and GeForce since 1.6.0, and almost every fix in the last releases went into it. Keeping
larp meant testing every change twice and shipping a second renderer most players no longer
used. From now on all our renderer work goes into vkx.

larp got this port to its first playable builds, and its texture, audio and save code still
runs inside vkx. Thanks to its authors and contributors.

What this means for you:

- **The engine choice on Play is gone.** If you had larp selected, the launcher now starts vkx
  with your vkx settings.
- **Your settings carry over by themselves.** Settings, your presets, imported profiles,
  **Extra variables** and the in-game menu's choices that use the old `LARP_` names load under
  their new `NATIV64_VKX_` names. Settings that only larp read are dropped. Nothing is written
  back until you save. If you start the runner yourself with an old `LARP_` variable set, its
  log names that variable once.
- **Built-in profiles lose the "vkx " prefix.** `vkx 1440p DLSS` is now `1440p DLSS`, and
  `vkx diagnostics` is `Diagnostics`. Your saved choice and any preset you saved in place of a
  built-in follow the new name.
- **No built-in profile uses DLSS frame generation any more**, on GeForce or through Radeon
  DLSS-G. Both kinds are still settings under **Settings > Graphics > vkx**.
- **The ANR profiles upscale with XeSS, and there are 1440p ones now.** `1440p XeSS + ANR 2x`,
  `1440p XeSS + ANR 4x`, `4K XeSS + ANR 2x` and `4K XeSS + ANR 4x` are for GeForce RTX 30, 40
  and 50. Radeon has the same four, starting with `AMD`. All use XeSS Quality: 1707x960 for
  a 1440p display, 2560x1440 for 4K.
- **Your larp presets stay on disk but are no longer listed.** Save the settings you want to
  keep as a vkx preset.
- **Saves don't change.** Import from larp builds still works.
- **The vehicle speed readout is gone.** Only larp's F9 panel drew it. We plan to bring it
  back in vkx's overlay.
- **The download is smaller.** It no longer carries vkd3d-proton, dxil-spirv, larp's
  replacement shaders or the shader compiler's library.

If vkx doesn't start on a card where you used larp, please open an issue with the log ZIP.

### Fixes

- **vkx no longer stops half a second after starting with `ReBAR placement failed` on some
  NVIDIA drivers.** Seen on an RTX 3090 with driver 595.45 (#30). vkx chose the memory type for
  a large buffer by the memory's properties alone, and that driver doesn't allow buffers in the
  type it chose. vkx now only picks types the buffer allows, and logs which ones those are.
- **The Play page's Frame rate row works with vkx.** It read only larp's log lines, so it
  stayed empty with vkx. It now shows vkx's rate each second, and with frame
  generation both the shown and the rendered rate.
- Four date and time conversions the game imports were missing and are now in, and a text
  comparison handles a missing string the way Windows does. Both come from upstream nativ64
  (Ybucaille, with FJKiXfaR).

### Launcher

- **Benchmark** is a new page under **Maintenance**. It measures a minute of play with your
  current settings and keeps a history, so you can compare runs after changing a setting or a
  driver. On a machine that has already played, it continues your latest save from a copy
  and slowly turns the camera. Otherwise it measures the title screen. Your saves aren't
  touched.
- **No new Prepare is needed.** vkx's shader translator is the same as in 1.7.0, so your shader
  cache stays valid.

### Credits

Thanks to sagaro for the RTX 3090 report (#30), to Ybucaille and FJKiXfaR for the upstream
nativ64 fixes, and to larp's authors and contributors.

## 1.7.0

### DLSS and FSR 4 are still being refined

DLSS and FSR 4 both run in vkx, but we are still tuning them. Fine foliage is the clearest
case: when either one renders below your screen resolution, swaying leaves can flash even
with the camera still. Buildings, roads and still bushes don't. The game was made for FSR 3.1,
which blurs over this, while DLSS and FSR 4 keep the detail sharp and show it as flashing. At
DLAA (100% render scale) the flashing is gone or close to it.

- **DLSS:** when **DLSS model preset** is on **Default** and DLSS renders below 100%, vkx now
  asks for model **E**. It was the steadiest on foliage in our tests, ahead of M and K. It is a
  little softer. DLAA still lets the driver choose. Any preset you pick yourself overrides this,
  including **NGX default**.
- **FSR 4 (experimental):** has no model to choose, so foliage still flashes below 100%. If it
  bothers you, use FSR 3.1 or a higher render scale until we improve it.

Expect more changes to both in the next releases. Reports of other scenes that flash or smear
under DLSS or FSR 4 help, with the profile and resolution you used.

### Prepare

- **The first start after updating runs a full Prepare once.** vkx's shader translator changed,
  so every shader is translated again. The Play page now checks which translator a Prepare was
  made with. If it differs, it asks you to prepare again instead of letting the first runs
  freeze while shaders compile.
- **A full Prepare is faster.** On our RTX 5090 test machine it went from 320 to 254 seconds.
  vkx builds two versions of each pixel shader and now decodes the shader once for both. Prepare
  also leaves one CPU thread free on machines with up to 16 threads, and two above that.
- **A fix to a single shader no longer translates everything again.** Only the shaders a fix
  names get new cache entries. In our test such a Prepare took 2 seconds.
- The end of the Prepare log has a timing summary: where the time went and which shaders took
  longest.

### Rendering

- **vkx starts again on Radeon with some newer Mesa builds.** A Mesa 26.3.2 update (seen on
  CachyOS) refuses every direct Wayland swapchain, and the game didn't open. vkx now tries one
  at startup and, if the driver refuses, switches to Mesa's copy path by itself. The check
  takes a few milliseconds. Nothing needs to be set.
- Black ground and square holes in the terrain are fixed. A shader that records mesh work wrote
  zero groups where it needed one.
- Coloured edges along water are gone. vkx clears an image the game discards before reusing it.
- Texture flicker seen on an RTX 5080 is fixed. Shaders now wait for descriptor updates after
  every dependency.
- **Split geometry** and **Ray tracing pool overlap** are new under **Settings > Graphics > vkx**,
  both experimental and on **Auto**. Split geometry runs six heavy geometry programs in two parts
  so more of their work is in flight, about 1 ms per frame on an RTX 5090 at 4K. Ray tracing
  pool overlap stops ray-tracing buffers the GPU can use at the same time from sharing memory.
  Auto turns it on for cards with 15 GB of video memory or more.
- Ray-tracing buffers move to system memory when video memory runs out, instead of stopping the
  game. This was seen on a 12 GB RTX 5070.
- A character update that names geometry on a streaming page the game has already unloaded no
  longer stops the game. That geometry is built empty for the frame.
- The ray-tracing page pool grows when it fills, instead of stopping the game. This was seen with
  XeSS Native and ANR at 4K.
- **With ANR frame generation, scene cuts show the real frame** instead of a frame generated
  across the cut. **Hold frames at scene cuts** is on by default.
- One of the game's internal memory pools grows from 20,000 to 80,000 entries. Busy scenes could
  run it dry, and the game then crashed.
- The HDR calibration you saved now applies from the start of a run. Before, it was lost until you
  changed it in the game's menu.
- Under vkx, photos from the game's photo mode are saved as PNG files. HDR pictures are converted
  to SDR. **Open photos folder** on the Saves page opens them.
- vkx lists 16:10 output sizes from 1280x800 to 3840x2400, alongside the 3:2 sizes.

### Ultrawide

- **The HUD sits at the screen edges at ultrawide resolutions.** **HUD placement** defaults to
  **Automatic**, which uses the edges when the output is wider than 16:9 and Menu and HUD
  scaling is on. **Centered** keeps the 16:9 layout.
- Full-screen movies stay 16:9 and centred when the HUD is at the edges.

### GeForce RTX 30 and 40 series

**Support is still alpha.** With these fixes the game runs on an RTX 3080, but performance on
RTX 30 series still needs work and we are working on it. They come from giaki3003's patch for
the RTX 3080, reviewed and rewritten in our tree:

- On every card, vkx binds a draw's pipeline before sending its shader parameters, and drops
  cached shader parameters after work that can change them.
- With **Safe Vulkan Paths** on, which is always the case on RTX 30 and 40 series:
  - each draw's parameters go out as one block;
  - the character skinning shaders are translated without a construct the RTX 3080's driver
    compiled wrongly;
  - post-processing images that keep their contents across frames no longer share memory,
    which showed as black 8x8 tiles.
- The indirect dispatch guard uses the card's own limits.
- On every card, the game's hang detector keeps getting fed while vkx translates a shader on the
  game's thread.

The crash in issue 18 is also fixed: vkx sent only half of a 64-bit table address when it
resent shader parameters, and now always sends whole 8-byte words. The checks that slow the
game, such as the graphics state refresh and the indirect dispatch guard, now come only with the
**vkx RTX 30/40 diagnostics** profile. Use it when you report a problem, and a normal profile
for play.

### In-game menu and keys

- **F10 opens an in-game settings menu** under vkx with Upscaling, Frame generation, Display,
  Game settings and Performance pages. With Cheats on, a last page holds the cheats. Rows start
  at the values the game started with. Rows marked "now" apply at once, and the others at the
  next launch. Enter applies, and Esc or F10 closes.
- **F11** releases the mouse in both engines. **Alt+Enter** switches fullscreen. **F9** steps the
  performance overlay through Off, FPS, Frame timing and Full. F8 no longer opens the cheats:
  they are the last page of the F10 menu.
- The cheats add **God mode** and **Vehicle god mode**.
- Keys you hold when the vkx window gets the keyboard, such as the Alt of Alt+Tab, reach the game
  only after you release them.

### Saves

- **One Saves page** under **Maintenance** lists your saves with the strongest check the launcher
  can make, the editing tools and the backups.
- **Save editor (alpha).** After a one-time **Save keys** setup, **Edit…** opens a gameplay save
  and shows every value in it. **Compare with…** lists what differs between two saves.
  **Save as copy…** writes an edited save to a new slot with the game's own signature. Your
  original is never changed. Back up your saves before you use it.
- **Edit in game** raises your cash when you load a save, through the game itself. Save in the
  game to keep it.
- **Folders** under **Maintenance** moves the vkx pipeline cache, the driver shader caches and the
  run logs to another folder or drive, with a checked copy. It also sets which folder the game
  uses for its saves, without moving them.

### PlayStation pads

- Pressing the touchpad presses View.
- **DualSense haptics** (on by default) play the game's haptic effects on a DualSense over USB.
  The pad's sound card needs its 4-channel profile.
- **DualSense speaker** and **DualSense throttle notch** are experimental and off by default.
- Button prompts switch to PlayStation symbols automatically when a PlayStation pad is connected
  at startup.
- The package includes `udev/70-nativ64-dualsense.rules` for pad access. See the launcher guide.

### Launcher

- The Play page warns when Resizable BAR looks off or the card's PCIe link runs on fewer lanes
  than it can use. The issue report lists both for every card.
- Diagnostic switches moved to the **Developer** page. The DLSS frame generation profiles show
  only for RTX 40 and 50 series, and the 3x profile only for RTX 50.
- The engine picker shows **larp (legacy)**. larp still works but gets no new features.

### Thanks

This release uses patches and pull requests from:

- **giaki3003**: the RTX 30 and 40 series fixes above, from their RTX 3080 patch.
- **somberstraw**: traced the RTX 30 and 40 crash in issue 18 to half-written table addresses
  and sent a patch.
- **DES**: pull request 28, the terrain, water-edge and texture flicker fixes.
- **vodka**: pull request 1596, which the water-edge fix in pull request 28 adapts.
- **mattebad**: the original work that vodka's pull request 1596 is adapted from.
- **dfmbrollins**: the performance work from their fork: split geometry, ray tracing pool
  overlap, the F10 settings menu and scripted stick input for testing.
- **PengVIn**: the memory pool and HDR calibration fixes, photo mode, the scene-cut hold,
  ray-tracing pool growth, God mode, held keys at focus, 16:10 sizes and the Resizable BAR check
  are ported from or modelled on their mod. The PlayStation pad features come from PengVIn and
  larp.

## 1.6.1

- vkx: the game no longer closes when you put on a diving suit while carrying a bag.
- Frame generation now works on Radeon desktops that list the BGRA8 screen format first. On those
  desktops vkx skipped every generated frame in SDR, so FSR, XeFG, DLSS-G, Motion and ANR frame
  generation added nothing. vkx now picks RGBA8 when the desktop offers it. HDR is unchanged.

## 1.6.0

### Rendering

- **vkx always translates the game's shaders.** The custom shader pack is no longer included. On
  GeForce RTX 50 series you can still type the full path of your own shader folder under **Shaders**.
- **Compute batching is always on, on every card.** The square shadows that batching caused with
  translated shaders are fixed, so the switch is gone. Radeon profiles now batch too. Tell us if you
  see square shadows or other new artifacts on Radeon.
- **Safe Vulkan Paths** is a new option under **Settings > Graphics > vkx**. It sends work to the GPU
  the way vkd3d-proton does where vkx can. It is always on for GeForce RTX 30 and 40 series and
  costs about 10% performance. Run **Prepare** again after changing it. The `vkx RTX 30/40 state
  diagnostics` profile is gone because Safe Vulkan Paths covers it.
- **VSync** is a new option under **Settings > Graphics > vkx**. Auto keeps vkx's own pacing. Try
  **On** if frame times look uneven at a steady 60 fps on a screen without VRR.
- vkx is no longer labelled experimental.
- **ANR FG 2x to 6x (beta)** is a new choice under **Settings > Graphics > vkx > Frame
  interpolation** on Radeon RX 5000 series and newer and on GeForce RTX 30, 40 and 50 series. It is
  Apex Neural Rendering's frame generation, included in the package, so there is nothing to
  download. It needs an upscaler (FSR, XeSS, Radeon preset M or DLSS) and replaces DLSS frame
  generation for that run.
- Four built-in profiles use ANR: `vkx 4K DLSS + ANR 2x` and `vkx 4K DLSS + ANR 4x` for
  GeForce RTX 30, 40 and 50 series, and `vkx AMD 4K FSR 4 (experimental) + ANR 2x` and `vkx AMD 4K FSR 4 (experimental) + ANR 4x`.
  ANR works with HDR and with **Menu and HUD scaling**, and its generated frames stay aligned when
  the picture is pillarboxed. The frame-rate cap counts rendered frames. **Space generated frames**
  is off by default; try it if frames arrive in bursts.
- The performance overlay's **Frame Gen** row names the generator, for example
  "2x ANR FG · 47 FPS rendered".
- On Radeon cards, a small garbled block at the bottom centre of the screen is gone. It showed while
  the HUD was faded out. The fix uses about 250 MB more video memory at 4K.

### Saves

- **Import saves** starts a scan as soon as it opens. It checks the usual larp, Victory and VictoryX
  folders, Wine and Proton prefixes, then your drives. A progress bar shows where it is looking,
  and each save set appears in the list as soon as it is found. You can preview a set before the
  scan ends. Cancel keeps what was found.
- **Export saves** writes your saves for larp, Victory or VictoryX, into a folder, a prefix or a ZIP.
  These engines use the same save format, so the export is a copy in their folder layout.
- The command line can back up, list and restore your saves (`--backup-saves`, `--list-backups`,
  `--restore-saves`).

### Weather

- **Settings > Sound and game > Starting weather** holds Sunny, Clear, Cloudy, Overcast, Rain or Fog
  from the start of each game you load. Live, the default, leaves the weather to the game's
  forecast. Forced rain now rains rather than only clouding over.
- With Cheats on, the cheats menu has a **Weather** row. Live hands the weather back to the game.
- The weather fixes under **Game bug fixes** now apply in vkx as well as larp. They stop the
  weather from standing still for days or turning over at once after a mission hands it back.
  The idea and the game calls come from the PengVIn mod menu and from larp-weather-fix.

### Launcher

- On Radeon, AMD Anti-Lag 2 shows as Off while vkx frame generation runs. Turning frame generation
  off restores your saved choice.
- **Smooth Motion** moved out of the Frame generation box to an On/Off switch under
  **Settings > Graphics**. It limits the game to 30 fps, and NVIDIA's driver adds a frame between
  rendered frames.
- **Delete shader cache and prepare again** now works under vkx too. It clears the compiled
  pipelines and the driver caches, then rebuilds every pipeline your runs have recorded.

**GeForce RTX 30 and 40 series support is still alpha.** Logs from `vkx RTX 30/40 diagnostics`
help, including successful runs.

## 1.5.6

**Menus, the map and the HUD now fit your screen by default in vkx.** This fixes the oversized interface at 1080p and 1440p on both AMD and NVIDIA. The game world still renders at your chosen resolution.

- Renamed **4K interface** to **Menu and HUD scaling** under **Settings > Graphics > vkx (experimental)**. You don't need a 4K screen to use it.
- **On: fit to screen** is the default for all vkx profiles. Choose **Off: unscaled** if you prefer the larger interface at lower resolutions. Restart the game to apply changes. No shader cache rebuild is needed for this setting.
- At 3840×2160, On keeps the interface separate during frame generation. Without frame generation, both choices look the same at 4K.

If a saved preset from 1.5.5 turns scaling off, choose On and save the preset again. The larp renderer is unchanged.

**RTX 30 and 40 series support is still alpha.** Please keep sending logs from `vkx RTX 30/40 diagnostics`, including successful runs. Load the profile, run **Prepare**, then **Play**. Click **Zip logs for a report** before starting another run. Review the ZIP before attaching it to an issue with your GPU, driver, RAM, ReBAR status and how far you got.

## 1.5.5

**We need logs from GeForce RTX 30 and 40 series users, especially runs with the `vkx RTX 30/40 diagnostics` profile.** This is a full 1.5.5 release. Support for these two GPU generations is **alpha**. An RTX 3060 reached gameplay, but it did not stay stable. We need reports from more cards, including laptops and full-ReBAR systems.

1. On **Play**, select **vkx** and **NVIDIA**. Choose **vkx RTX 30/40 diagnostics** and click **Load**. Please use that profile for the report, not the general `vkx diagnostics` profile.
2. Run **Prepare**, then **Play**. Try the same save or scene that gave you trouble. Don't clear your shader cache.
3. After the run, before starting another, click **Zip logs for a report** on Play. Review the ZIP before sharing it. Attach it to the relevant issue or open a new one. Include your GPU model, driver version, system RAM, whether ReBAR is enabled, how long you played and what happened. **Successful runs help too.**

Use `vkx RTX 30/40 shader diagnostics` only for a follow-up if the first log is inconclusive. Run Prepare again for that profile. The extra checks can change the result and use much more memory. If the first profile runs out of RAM, try your usual play settings with **Settings → Developer → GPU breadcrumbs → Full** instead. Return to a normal play profile afterward.

### Rendering and performance

- **vkx is now the default on AMD and NVIDIA.** The launcher keeps an explicit engine choice. You can still select **larp** on Play.
- RTX 30/40 cards use the normal GeForce play profiles. vkx automatically selects Translated shaders, refreshes graphics state and uses SDR with HDR set to Auto. Three targeted shader fixes cover vehicle lighting, wind and water. Cards with a small BAR can use system RAM for bulk uploads when supported. Full ReBAR keeps the normal VRAM path.
- Custom and Mixed shaders are available on GeForce RTX 50 series. Compute batching defaults to Auto and stays off with Translated shaders to avoid square shadows.
- **New vkx profiles** cover native rendering, upscaling and frame generation at 1080p, 1440p and 4K. The launcher filters profiles by graphics card and available runtimes. Only 4K profiles enable the separate 4K interface by default.
- Added FSR 3.1, FSR 4 (experimental), Intel XeSS and Radeon DLSS preset M to vkx. Added Motion 2x, AMD FSR frame generation, Intel XeFG and Radeon DLSS-G. Frame generation and the Radeon DLSS paths are experimental. The launcher avoids stacking generation with Smooth Motion. AMD Anti-Lag 2 is enabled by default on supported drivers when interpolation is off.
- Improved shader preparation, reuse of graphics memory and Wayland game hints. Fixed overlapping local shadow tiles and improved missing reflection hit distances for ray reconstruction. Added native 3:2 display modes and controls for vignette, depth of field, heat haze and minimap zoom.
- Fixed an illegal-instruction crash on CPUs without CLWB, including the path used for CPU-accessible graphics memory.

### Controls and launcher

- Direct mouse camera defaults to On in vkx. F10 releases the mouse. Controller detection, keyboard bindings and mouse button prompts have been updated. Rumble defaults to On. DualSense triggers and lighting default to Game controlled. Bluetooth light-bar behavior is still under investigation.
- **F8** opens the optional single-player Cheats menu in vkx. Enable it under **Settings → Sound and game** before starting. Some actions, including money changes, can persist in saves.
- **Owned products** lets you enter Store product IDs for add-ons you own. No IDs are included. The list starts empty, stays local and does not install content.
- F9 cycles the performance overlay. You can adjust its background transparency. The overlay distinguishes a pending upscaler from one that has actually run. **Shift+F7** records a performance sample. Review or export it in History. F7 remains the separate frame capture key when enabled.
- Added manual update checks, issue report previews and clearer dependency instructions. No automatic log uploads. vkx play profiles decode Opus on a worker thread and use a 40 ms audio buffer by default.
- For intermittent distortion, enable **Sound and game → Audio clipping diagnostics**. For a streaming geometry stop, enable **Developer → GPU resource history**. Both are off during normal play.

### Thanks

- **Nyutt** for PRs #11 and #12, the local shadow atlas fix and half-resolution reflection hit-distance recovery.
- **Rollins** for the frame generation fixes.
- **byte** for the initial progress on GeForce RTX 30 and 40 series.

Thanks to everyone who tested builds, sent logs and helped narrow down problems across different hardware.

## 1.5.5-rc1

This is a test build. The launcher now selects vkx on all detected NVIDIA cards unless you
already picked an engine. Other systems default to larp. You can change engines on Play.

- **Square shadows:** Auto turns compute batching off for Translated shaders. With Custom
  shaders, try **Compute batching > Disabled** or load **vkx Square shadows (disable batching)**.
  This profile keeps your other choices. Compare the same scene after restarting.
- **Black menus:** Try **vkx RTX 30/40 Compatibility (experimental)**. It uses 1080p SDR,
  refreshes graphics state and checks indirect work counts. We have not verified it on a 4090.
  If vkx won't start or the picture stays black, switch to larp.
- **Diagnostics:** The vkx diagnostics profile now records resource history and checkpoints.
  These checks can affect timing. Switch back to a normal play profile afterwards.
- **Smooth Motion:** Built-in play profiles leave it off. Saved settings keep your choice.
- **larp:** Fixed streaming memory accounting and unnecessary GPU startup on CPU-only fence
  waits. Limited queued pipeline writes by size and reduced repeated work during texture streaming.

## 1.5.4

- Fixed a vkx startup allocation failure reported in #9 on an RTX 5070 Ti with 16 GB of system
  RAM. vkx now sizes the streaming pool to fit the game's memory budget, even when the graphics
  card has room for a larger pool. No settings change is needed.
- The allocation that failed in #9 now passes in a test using the reported memory limits. We
  still recommend 32 GB of system RAM for gameplay.
- Fixed **Prepare** on NVIDIA laptops where **Play** found the GPU but larp could not match its
  name in the PCI database. If you added `NATIV64_GPU="RTX 4070"` to **Extra variables** for
  this problem, you can remove it.

The reporter for #4 confirmed that 1.5.3 restored the full Settings menu on an RTX 5080.
The RTX 30- and 40-series black screen in #6 is separate. Use **larp** if you encounter it.

## 1.5.3

- Both engines can show PlayStation button prompts. Under **Settings > Controls**, you can also
  let the game control the adaptive triggers and light bar on a DualSense or DualSense Edge.
  Each option is independent and off by default. The effects need write access to the selected
  controller's `hidraw` device. Thanks to deadkid15 for the controller changes in PR #5.
- On GPUs that support native A8 render targets, vkx now writes alpha correctly when drawing
  the Settings menu. This addresses missing menu content reported in #4.
- vkx now releases pending swapchain images before requesting another one when the window is
  hidden. This fixes a timeout when minimizing or hiding the window. The log now records window
  state, skipped frames and a brightness sample to help diagnose black screens.
- Both engines now handle a startup crash on CPUs that cannot execute the game's `CLWB`
  cache write-back instructions.

### Still open

- The fullscreen black screen and native 4K ghosting in #3 are still under investigation.
  For ghosting above 2560x1440, try a 4K DLSS or FSR preset instead of native rendering.
  The larp log now identifies render targets that still use a lower resolution.
- For a black screen with vkx on RTX 30- or 40-series cards, select **larp** on Play.
  This release does not fix #6.

## 1.5.2

- **Engine selection.** The launcher now defaults to vkx only on detected GeForce RTX 50-series
  cards. Other cards and unknown models start on larp. Saved choices still win. If you chose vkx
  on an RTX 30 or 40 and see a black screen, switch to larp on Play. This release changes the
  default, not the underlying rendering problem.
- **vkx diagnostics.** Load this profile to record individual GPU operations, check GPU memory,
  show frame timing and collect thread stacks on a hang. Switch back to a play profile afterwards.
- **4K interface, PR #7.** At other output sizes, vkx scales the menus and HUD from a separate
  3840x2160 image. Turn off **4K interface** in Graphics to restore the previous behaviour.
- **Wayland HDR, PR #8.** With HDR set to On, vkx prefers a native Wayland window on Wayland
  desktops. Auto and Off keep SDL's default. Thanks to craftycorvid for both changes.
- **Linux packages.** The AppImage includes glibc, Python, PySide6 and the Vulkan loader.
  The tarball now bundles generic x86-64 runtime libraries. The runner no longer needs
  libcrypto for hashing. Source builds no longer require libblake3 or SPIRV-Tools for vkx.
- This build runs the base game only. It does not install or read offline add-on IDs.

## 1.5.1

- **Game-folder picker.** Play gains a **Choose game folder…** button: pick the folder with
  `MicrosoftGame.config` and the launcher writes `game_dir` to `config.toml` for you and
  re-checks the files. No hand-editing needed for first run.
- **DLSS works out of the box.** The release now bundles the DLSS feature libraries (SR, FG,
  ray reconstruction) from the NVIDIA DLSS SDK in `lib/dlss/`, and the launcher points
  `LARP_DLSS_PATH` there for both vkx and larp. No system model folder is needed (the Linux
  driver installs none). DLSS 5 neural rendering (`nvngx_dlssnr.dll`) is still a user drop-in —
  it is NVIDIA's proprietary binary with no redistribution licence.

### Known issues

- **vkx gives a black screen on NVIDIA RTX 30- and 40-series cards.** Only the RTX 5090
  (50-series) has been played. On a 30- or 40-series card, choose **larp** on Play until this
  is fixed.

## 1.5.0

This release adds a second renderer, **vkx**, and makes it the default on NVIDIA cards. larp
(the D3D12-over-vkd3d renderer) stays the default on AMD and the fallback everywhere. Pick the
engine on **Play**; every choice is saved. A launcher upgraded from before 1.5.0 on an NVIDIA
card moves to vkx on its own.

### The vkx renderer

- vkx is a direct-Vulkan renderer adapted from a C++ port its author donated. It runs the
  title's console D3D12 without vkd3d-proton. It needs an NVIDIA card; the launcher offers it
  only when a vkx-capable runner and an NVIDIA card are present, and falls back to larp
  otherwise.
- Built-in vkx profiles: `vkx 1440p DLSS` (the first entry, full play settings), `vkx 1080p
  DLSS` (DLAA), `vkx 4K DLSS` (Performance), `vkx 1440p DLSS 5` and `vkx diagnostics`. The
  DLSS profiles use ray reconstruction with the pre-transparency picture and a 60 fps cap.
- **Custom shaders** ship in `lib/vkx-shaders/`: the donated renderer's built shader pack.
  **Settings > Graphics > vkx > Shaders** is **Custom** by default; **Translated** makes vkx
  translate every program itself. The custom set draws the car glass and the rest correctly.
- **Prepare** under vkx prebuilds the pipeline cache ahead of play. The first start is still
  slow while pipelines compile; a shader-building indicator shows progress, and F9 steps the
  performance overlay (off, fps, frame, full).
- New under vkx: **HDR** (Auto/On/Off) on Graphics, and the **Screen** connector choice on
  Display now applies to both engines. The window's close button ends the game.

### DLSS 5 neural rendering (drop-in)

vkx can use NVIDIA's DLSS 5 neural rendering library (`nvngx_dlssnr.dll`). The release does
**not** bundle it: it is NVIDIA's proprietary binary with no redistribution licence. To use
it, place your own copy — the unmodified 310.9.16.0 build from a game you own — in
`lib/dlss-nr/` of the unpacked release, or in `~/.local/share/nativ64/dlss-nr/`. The runner
loads only that known build (it checks the SHA-256) and refuses any other file. Turn on
**Neural rendering** under Graphics > vkx, or load `vkx 1440p DLSS 5`. Without the file the
launcher says so and the other DLSS features still work.

### Launcher

The launcher opens on **Play** with file, card, shader and controller readiness as flat
coloured labels plus the last run's summary. Settings are sidebar pages (Graphics, Display,
Controls, Sound and game, Profiles, Advanced, Developer); Prepare, History and Saves are under
Advanced. There is no developer flag any more: the developer options are always shown.
`--developer` is accepted and ignored so older desktop entries still start.

### Known issues

- **vkx gives a black screen on NVIDIA RTX 30- and 40-series cards.** Only the RTX 5090
  (50-series) has been played. On a 30- or 40-series card, choose **larp** on Play until this
  is fixed.
- vkx frame generation does not generate frames yet (the log shows `fg_frames generated=0`).
  Leave it off; the DLSS profiles do not enable it.
- A cold vkx start compiles pipelines for several minutes before the title accepts input.
  Prepare ahead of time, or let the first start build the cache.
- AMD cards use larp.
- Everything under 1.3.5 still applies to larp.

## 1.3.5

- The desktop pointer hides over the game window without locking the mouse. Set
  `NATIV64_CURSOR=show` to keep it visible.
- With Upscaler off, choose **Native (full resolution)** under **Render scale (upscaler off)**
  or load a profile ending in `native`. This sets `LARP_NATIVE_RENDER=1`. At 4K it draws
  3840x2160 instead of 2560x1440 and keeps TAA2 for anti-aliasing. Restart after changing it.
- Play profiles leave diagnostics off and load `prefix-player`, the vkd3d-proton build
  without trace logging or assertions. For crash or freeze reports, load `NVIDIA diagnostics`
  or `AMD diagnostics`. Both use `prefix-diag2`. See [Reporting a problem](README.md#reporting-a-problem).
- Linux now chooses which CPUs run the game's threads. Turn on **Apply the title's thread affinity**
  or set `NATIV64_THREAD_AFFINITY=1` to use the game's CPU masks again. Thread priorities do not change.

### Known issue

The launcher starts on NVIDIA, even on an AMD-only machine. It does not switch on its own.
On Settings, set **Graphics card** to **AMD** before you press Prepare or Play.

## 1.3.0

The AMD FSR profiles now select FSR 4 (experimental). This release also adds mouse
controls, ultrawide output, an X11 window and a save importer. Both the launcher and
the game window show the version in the title bar.

### Input

- Turn on Direct mouse camera and click the game window to capture the pointer. Move the
  mouse to look around or select a weapon-wheel slot. The right stick still works. F10
  releases capture. Hold Shift while moving to sprint; in a vehicle the movement keys
  steer, accelerate and brake.
- Click menu entries, scroll through lists, and drag the pause map to pan. The wheel zooms
  around the pointer. Button prompts > Keyboard shows bound keys on static icons;
  animated prompts keep their controller icons.
- Detect controllers lists pads by name and backend. Save a choice for Play or leave it
  on Automatic. A missing pad no longer requires a settings change. `./run.sh --list-pads`
  lists the devices and explains which ones the backend would pick or skip.

### Displays

- Choose 2560x1080, 3440x1440 or 5120x1440 for a wide scene with a centered 16:9 HUD.
  Screen edges moves HUD elements outward instead. The centered layout stays the default.
- With both displays available the runner tries Wayland first, then X11 if the connection
  fails. `NATIV64_WINDOW_BACKEND=wayland` or `x11` selects one without fallback. A
  Wayland session does not need X11 libraries to start the runner.

### Save import

The launcher's Saves page finds upstream larp saves in Wine prefixes and converts them
without starting the game. It reads versioned containers and older loose saves, previews
the destination and backs up native saves before replacing them. Restore can put a backup
back. Use Scan more drives or `--import-saves --scan-deep` for prefixes on another mount.

### Rendering

- FSR 4 (experimental) ships with a Vulkan sidecar, FP8 and INT8 weights, and shaders.
  It uses the game's color, depth and motion views, cropping oversized images and
  converting formats when needed. It chooses a model for the enabled GPU features.
  If the sidecar cannot start or record a frame, larp resets the frame and uses native
  FSR 3.1. The model pipelines build while the game loads, so the first upscaled frame no longer
  waits for that compilation. The log names the active backend and reports slow recordings.
- FSR 3.1 is a separate, non-experimental choice. It writes the game's packed RGB9E5
  output through a temporary target rather than handing scaling back to the game. Motion-
  vector frame generation can use that output. After native upscaling, larp tells
  vkd3d-proton to bind its descriptors again for the next draw.
- Recorded draws, copies and frame generation keep their source images and buffers alive
  until the GPU finishes with them. Reusing a guest address no longer makes a recorded
  copy read the replacement allocation. A failed fence wait does not count as completion.
- Upstream larp changes correct tiled shadows on wave32 hardware, group small mip levels
  at their tile origin, and let queued graphics work proceed around shaders still compiling.
  Slow-frame logs also identify time spent submitting synchronous saves.
  The shader cache key changed. Run Prepare or let the first start translate shaders again.

### Known issues

- FSR 4 (experimental) can still hitch occasionally. A change of active render
  size can switch the backend to FSR 3.1. Choose FSR 3.1 directly to skip the sidecar.
- The X11 backend has not been tested with the game on a real Xorg session.
- Screen-edge HUD placement can stretch individual elements. Use the centered layout instead.
- The earlier limits still apply: cold pipeline builds delay input, driving can hitch, and
  plain 4K can exhaust graphics memory on a 16 GB AMD card. See the README for settings.

## 1.1.0

This release takes fixes and pipeline changes from upstream larp.

### Changes from upstream larp

- Three of larp's replacement shaders now guard against zero, infinite and NaN values
  (upstream larp PR #1418). Bad values there can spread into bloom and wash the screen out
  with light, which happened once in a 1.0.0 run. Whether this fixes that run's blowout is
  not known yet.
- Root signatures are reused per device instead of being created for every pipeline.
- The pipeline catalog reuses the index it read at startup, and checks each saved shader's
  stage before replaying it. One damaged line in the quad pipeline list no longer stops the
  rest of the catalog from saving.
- Fixed a hang where a draw could wait forever for a pipeline that startup warming skipped,
  when no pipeline worker thread was running.
- The count of pipelines created during play now includes ones a worker built while the game
  waited. The old count showed 0 during the worst driving hitches.

### New switches, off by default

- `LARP_PIPELINE_WAIT_MS=8 LARP_PIPELINE_WAIT_MULTI_DROP=1` skips mesh draws whose pipeline
  isn't ready, on every frame until it is, instead of waiting. Expect missing geometry for a
  few frames in exchange for shorter hitches.
- `LARP_WARM_MANIFEST=on` (or `verify`) lets later starts skip building pipelines the driver
  already has cached. The record is tied to the loaded vkd3d-proton build and driver version.
- `LARP_PIPELINE_WORKER_BOOST=1` raises a pipeline worker's priority while the game waits on
  it, and doesn't lower it again afterwards.

### Known issues

- Driving can hitch for up to about a second. The worst hitches were waits for pipelines
  another thread was building.
- Everything listed under 1.0.0 still applies.

## 1.0.0

Larp is the only renderer. The tarball needs glibc 2.44 or newer, so it runs
on rolling distributions only (Arch, CachyOS, openSUSE Tumbleweed and the like). On other
distributions, build from source. You need your own copy of the game files.

### Launcher and rendering

The launcher has a Help tab, a `diagnostics` profile and twelve fullscreen play presets.
The plain presets leave Upscaler off. The game renders at two thirds of each output
dimension and upscales the picture itself.

| NVIDIA, game upscaler | NVIDIA, DLSS | AMD, game upscaler | AMD, FSR |
| --- | --- | --- | --- |
| `NVIDIA 1080p` | `NVIDIA 1080p DLSS` | `AMD 1080p` | `AMD 1080p FSR` |
| `NVIDIA 1440p` | `NVIDIA 1440p DLSS` | `AMD 1440p` | `AMD 1440p FSR` |
| `NVIDIA 4K` | `NVIDIA 4K DLSS` | `AMD 4K` | `AMD 4K FSR` |

Frame-rate cap offers 30, 40, 60, 120 and
240 fps. All play presets use 60.

Resolution now sets the swap chain size as well as the scene output. Upscaler offers Off
(the game's own upscaler), DLSS through NGX on NVIDIA RTX cards, or FidelityFX FSR 3.1.6
on any vendor's card. Both native upscalers are experimental and can run slower than the
game's own upscaler, which renders at the same two thirds of each dimension as the Quality
presets. On the RTX 5090, 4K with the game's upscaler ran faster than 4K with DLSS Quality.
Start with the plain presets.
With either one, select MVFG and a multiplier to generate frames from the game's motion vectors.

### Changes from upstream larp

- Shader translation used 27% less CPU time for wave32 and 34% less for wave64. Prepare
  rebuilt the shader cache in about 63 seconds on 32 threads. The translation cache key
  changed, so existing shaders need translating once more.
- Reverb now uses a real FFT and runs about four times as fast per audio block.
- Larp reads settings files marked as UTF-16 and keeps readable settings when a file has
  damaged text. A warning gives the line number. If the game overwrites an explicit Object
  detail (LOD) setting, larp restores it.
- At startup, larp refuses a GPU that reports no Shader Model 6.6 mesh shaders or no
  barycentrics. It also refuses DXR tier 0. For diagnostics only, `LARP_ALLOW_NO_RT=1`
  bypasses the DXR refusal, not the other two checks.
- The renderer makes fewer CPU-side allocations and copies. It reuses scratch buffers for
  texture uploads and reads pipeline catalog entries without copying them.

### What works

- Frame rates from the most recent play runs:

  | Card | Output | Upscaler | Median fps in the world |
  | --- | --- | --- | --- |
  | RTX 5090 | 1920x1080 | the game's | 44 and 55 (two runs) |
  | RTX 5090 | 2560x1440 | DLSS at 0.58 scale | 49 |
  | RTX 5090 | 3840x2160 | DLSS Quality | 31 |
  | RX 9070 XT | 2560x1440 | the game's | 51 |
  | RX 9070 XT | 2560x1440 | FSR Quality | 50 |
  | RX 9070 XT | 3840x2160 | the game's | 40 |

  Each figure is the median of larp's 5-second frame-rate samples once the world was drawing,
  with a 60 fps cap. The RTX 5090 runs at 1080p and 1440p used the build from just before this release.
- larp's performance panel shows frame rate, frame times, lows, GPU load and memory. The
  built-in profiles leave it off. Press F9 to show it.
- F10 opens larp's settings menu. The launcher's "Cheats" setting adds a page of
  single-player cheats there. It is off by default.
- On NVIDIA, the driver's Smooth Motion frame generation works and the NVIDIA presets enable it.

### Known issues

- A cold start can take about 12 minutes while the pipelines are built, and the title takes
  no input until they are. Later starts are shorter. The launcher's Prepare translates the
  shaders ahead of time.
- Some hitches remain when the title meets a pipeline for the first time.
- Keeping every pipeline in memory costs about 11 GB of RAM.
- `AMD 4K` (4K without FSR) runs the 16 GB RX 9070 XT out of graphics memory. Use FSR or
  1440p on 16 GB AMD cards. The README lists memory advice for each setting.
- Only the two cards above have been tried.
