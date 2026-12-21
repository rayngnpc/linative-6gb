# nativ64 for Linux

nativ64 runs an Xbox Series title's x86-64 code directly on Linux. It supplies the system
services the game expects and renders through Vulkan. You don't need Wine, Proton or a VM
at runtime. You do need your own unpacked game files. This repository contains no game files
or instructions for obtaining or decrypting them.

**1.8.5 adds mods.** The launcher includes VISE, a script extender, with its menu and console,
and the outfit studio Villain Wear. Add Luau scripts and Linux plugins on the new Mods page.
1.8.5 also gives the launcher a new look with themes, fixes the crashes a few minutes in that
a full texture cache caused, keeps that cache across reboots on btrfs, and adds 221 Lua
functions and Radeon latency and shader work. Radeon users: run Prepare once after
updating. See [the release notes](RELEASE-NOTES.md#185).

**vkx runs on AMD Radeon and NVIDIA GeForce.** Radeon users can start at native resolution or
try FSR, XeSS and experimental DLSS preset M.

**GeForce RTX 30 and 40 series support is alpha.** The game runs on an RTX 3080 since 1.7.0,
but performance on RTX 30 series still needs work. On an RTX 3060 12 GB, Auto runs Medium at
1920x1080 with XeSS at about 20 fps in our benchmark scene. We need
[diagnostic logs](#rtx-30-and-40-series-reports) from both generations, including successful
runs. Use a normal GeForce profile for play.

[Quick start](#quick-start) · [Choose a profile](#choosing-settings-for-your-hardware) ·
[Controls](#launcher-and-in-game-controls) · [Known issues](#known-issues) ·
[Report a problem](#reporting-a-problem) · [Build from source](#build-from-source) ·
[Release notes](RELEASE-NOTES.md)

## Quick start

Download the **AppImage** or **tarball** from the repository's **Releases** page, along
with its matching `.sha256` file. Run the commands for **one** package in the download
folder. If the checksum check fails, stop and download both files again. If a download
button on the Releases page doesn't work, use the direct links in the release description.

### AppImage

Recommended for most systems. It includes glibc, Python, PySide6, Qt and the Vulkan loader.
You still need your system's graphics driver. Install FUSE 3 for normal startup.

```sh
sha256sum -c nativ64-linux-1.8.5-x86_64.AppImage.sha256
chmod +x nativ64-linux-1.8.5-x86_64.AppImage
./nativ64-linux-1.8.5-x86_64.AppImage
```

Without FUSE, add `--appimage-extract-and-run` to the last command. Startup takes longer
because the AppImage unpacks itself first.

### Tarball

Use this if you prefer an unpacked folder. You need glibc 2.44 or newer, a current Vulkan
loader, Python 3.11 or newer and PySide6 for the launcher window. Check glibc with
`ldd --version`. If it's older, use the AppImage or build from source.

```sh
sha256sum -c nativ64-linux-1.8.5-x86_64.tar.zst.sha256
tar --zstd -xf nativ64-linux-1.8.5-x86_64.tar.zst
cd nativ64-linux-1.8.5-x86_64
./run.sh
```

### First launch

1. On **Play**, click **Choose game folder…**. Select the folder containing
   `MicrosoftGame.config` and the executable it names.
2. Select your **Graphics card**. **Settings: Auto**, the default, picks the graphics settings
   for your card from its model, video memory and screen size. The line under Settings says
   what it picked. Under Auto you can still choose the **Resolution**, a **Target** frame rate
   and an amount of **Frame generation**. To choose everything yourself, set Settings to
   **Custom** or pick a profile below and click **Load**. The launcher filters the list by card and installed components.

   | Card | Start with | What to expect |
   | --- | --- | --- |
   | AMD Radeon | `AMD 1080p` | Native 1080p, Translated shaders, no frame generation |
   | GeForce RTX 50 series | `1440p DLSS` | DLSS Quality with ray reconstruction |
   | GeForce RTX 30 or 40 series | `1080p native` | Native 1080p with automatic compatibility settings |

3. Open **Prepare** in the sidebar and click **Prepare**. This optional step builds the
   shader cache without starting the game. It can take a while on the first run. Skipping
   it moves more compilation into startup and play. If your graphics driver can't run vkx,
   Prepare says which driver you need.
4. Return to **Play** and click **Play**. The first launch can still take several minutes.
   Watch the shader count in the corner for progress.

Run Prepare again after changing cards, drivers or shader sources. Running it after a play
session also lets vkx reuse pipeline descriptions recorded during that session. **Keep your
existing shader cache when upgrading.** If a driver update or crash leaves the cache unusable, **Delete
shader cache and prepare again** on Prepare clears vkx's compiled pipelines and the driver caches,
then rebuilds every pipeline your runs have recorded.

If the launcher won't open, run `./run.sh --self-check` or
`./nativ64-linux-1.8.5-x86_64.AppImage --self-check`. This checks the package and lists
detected cards without reading game files. You only need one GPU vendor.

## Requirements

- x86-64 Linux, a CPU with the x86-64-v3 instruction set including AVX2, and a Wayland or
  Xorg session. The launcher uses systemd to limit memory use. Audio uses PipeWire or PulseAudio.
- A GPU with mesh shaders, fragment shader barycentrics and hardware ray tracing, plus a
  current Vulkan driver. vkx needs Vulkan 1.4 and `VK_EXT_descriptor_heap`. NVIDIA drivers
  from the 595 series and Mesa RADV 26.2 or newer have it.
  On Radeon, use Mesa RADV. Detecting a card doesn't guarantee driver support.
- We recommend **16 GB of VRAM and 32 GB of system RAM**. These are guidelines, not hard
  cutoffs. With less memory, start at 1080p without frame generation. Diagnostic profiles
  can use considerably more RAM than play profiles.

Version 1.5.5 fixes a crash on CPUs without the `CLWB` instruction. It doesn't remove the
x86-64-v3 requirement.

### Tested on

We tested on a Radeon RX 9070 XT with Mesa RADV 26.3.2 and a GeForce RTX 5090 with driver
620.85.02, on CachyOS with KDE Plasma and Wayland. The RTX 3060 tests were separate and
showed that RTX 30/40 support still needs work. We welcome reports from other cards,
including laptops.

## Choosing settings for your hardware

Start without frame generation. Check the image and mouse response in a scene you can
repeat, then change one setting at a time. The 32 play profiles cap **rendered** frames
at 60 FPS. This is a limit, not a performance estimate.

### AMD Radeon

| Output | Native | Upscaling |
| --- | --- | --- |
| 1080p | `AMD 1080p` | `AMD 1080p FSR 3.1` |
| 1440p | `AMD 1440p` | `AMD 1440p FSR 4 (experimental)` or `AMD 1440p XeSS` |
| 4K | `AMD 4K` | `AMD 4K FSR 4 (experimental)` or `AMD 4K XeSS` |

At 1440p, the FSR and XeSS profiles use Quality scale. At 4K, the FSR profile renders a
1080p scene and XeSS renders a 1440p scene. For experimental Radeon DLSS, try
`AMD 1440p DLSS M` without generation first.

The release includes the FSR, Intel and Radeon runtimes. If FSR 4 (experimental) or XeSS
can't process a frame, vkx can fall back to FSR 3.1. Press **F9** to see which upscaler
actually ran. A **pending** label means the selected upscaler hasn't processed a frame yet.

On supported drivers, vkx enables AMD Anti-Lag 2 by default when frame generation is off.

### NVIDIA GeForce

| Output | Native | Upscaling |
| --- | --- | --- |
| 1080p | `1080p native` | `1080p DLSS` uses Quality scale without ray reconstruction |
| 1440p | `1440p native` | `1440p DLSS` uses Quality with ray reconstruction. Try `1440p DLSS Balanced` to reduce GPU load. |
| 4K | `4K native` | `4K DLSS` renders at 1080p. `4K DLSS Quality` renders at 1440p with High settings. |

For native 1440p with anti-aliasing and ray reconstruction, try `1440p DLAA`.
The release includes the NVIDIA libraries for DLSS upscaling, ray reconstruction and
frame generation. Only [DLSS 5 neural rendering](#dlss-5-neural-rendering-drop-in) needs
an extra file.

**RTX 30 and 40 series:** Leave **HDR** on Auto. vkx uses Translated shaders, Safe Vulkan Paths and SDR. Safe Vulkan Paths stays on for these cards.
The three shader fixes for vehicle lights, wind and water apply only to these generations.
No special play profile or Extra variables are needed.

Keep Resizable BAR enabled when available. With full ReBAR, vkx uses the normal VRAM path.
On supported RTX 30/40 systems with a small BAR, vkx can use system RAM for bulk uploads
instead. That costs RAM and can reduce performance.

### Frame generation

Frame generation is experimental. It adds displayed frames between rendered ones without
speeding up the simulation. If the camera feels delayed, turn generation off and compare
**rendered FPS** in [History](#performance-recording) before trying a different generator.

| Card | Profiles with frame generation |
| --- | --- |
| Radeon, AMD FSR | `AMD 1440p FSR 4 (experimental) + FG 2x`, `AMD 4K FSR 4 (experimental) + FG 2x` |
| Radeon, Intel XeFG | `AMD 1440p XeSS + XeFG 2x` |
| Radeon, ANR (beta) | `AMD 1440p XeSS + ANR 2x`, `AMD 1440p XeSS + ANR 4x`, `AMD 4K XeSS + ANR 2x`, `AMD 4K XeSS + ANR 4x` |
| GeForce, including RTX 30 | `1440p DLSS + XeFG 2x`, `1080p FSR 3.1 + FG 2x` |
| RTX 30, 40 and 50, ANR (beta) | `1440p XeSS + ANR 2x`, `1440p XeSS + ANR 4x`, `4K XeSS + ANR 2x`, `4K XeSS + ANR 4x` |

You can also select **Motion 2x** under **Frame interpolation**. It uses depth and motion
vectors. AMD FSR generation adds optical flow. **ANR FG 2x to 6x (beta)** is Apex Neural
Rendering's frame generation, included in the package for Radeon RX 5000 and newer and
GeForce RTX 30, 40 and 50. It needs an upscaler and works with HDR and **Menu and HUD
scaling**. The 60 FPS cap counts rendered frames, so ANR 2x can show up to 120. If generated
frames arrive in bursts, set **Space generated frames** under **Settings > Graphics > vkx** to
On. It can add a little latency. Choose one generator at a time. The launcher
turns off NVIDIA Smooth Motion for runs with vkx frame generation without changing your
saved preference. Smooth Motion, the On/Off switch under **Settings > Graphics**, limits the
game to 30 fps and lets NVIDIA's driver add a frame between rendered frames.

### Shaders

vkx translates the game's shaders on every card, and the release includes no custom shaders.
On a **GeForce RTX 50 series** model you can type the full path of your own shader folder in
**Shaders**. Select the specific model rather than a generic `NVIDIA` filter. Other cards use
Translated for Prepare and Play, even if an old preset names a folder. Compute batching is
always on.

### DLSS 5 neural rendering (drop-in)

The RTX 50 profile `1440p DLSS 5` needs your own unmodified `nvngx_dlssnr.dll`,
build `310.9.16.0`. It isn't bundled. The runner checks the file's SHA-256 and rejects
other builds. Put it in one of these locations:

- AppImage or tarball: `~/.local/share/nativ64/dlss-nr/` or `$XDG_DATA_HOME/nativ64/dlss-nr/`
  if you set `XDG_DATA_HOME`.
- Unpacked tarball only: `lib/dlss-nr/` in the release folder.

Load the profile or turn on **Neural rendering** in **Settings > Graphics > vkx**.

## Launcher and in-game controls

| Key in vkx | Action |
| --- | --- |
| **F9** | Cycle the performance overlay: off, a bar across the top, fps, frame and full. Its footer shows the nativ64 version. At the Full level it also shows your card and driver. |
| **F10** | Open or close the in-game settings menu. With Cheats on, its last page holds the cheats. On a controller, press Start and View together. |
| **F11** | Release the mouse. Click the game window to capture it again. |
| **Alt+Enter** | Switch between fullscreen and a window. |
| **Shift+F7** | Start or stop a performance recording, up to 30 seconds. |
| **F7** | Capture two frames of rendering details when **Frame capture** is enabled. |

### Menu and HUD scaling

Under **Settings > Graphics > vkx**, look for **Menu and HUD scaling**.
In 1.5.5 this was called **4K interface**. It controls the size of menus, the map and HUD,
not the resolution of the game world.

- **On: fit to screen** is the default for all vkx profiles. At 1080p and 1440p it scales
  the 4K interface down to fit. You don't need a 4K display.
- **Off: unscaled** keeps the original pixel sizes. Choose it if you prefer larger menus
  and HUD elements at lower resolutions.

At 3840×2160, On keeps the interface separate during frame generation. Without frame
generation, both choices look the same at that resolution.

Restart the game after changing this setting. You don't need to rerun Prepare. If an older
saved preset switches scaling off, select On and save that preset again.

### Mouse and keyboard

**Settings > Controls > Direct mouse camera** is on by default in vkx. Mouse movement
controls the camera directly instead of simulating a right stick. Restart after changing it.
In menus, click to select and scroll to move through a list. On the pause map, drag to pan
and scroll to zoom. **Button prompts** can show keyboard bindings or PlayStation symbols.

### Controllers

Click **Detect controllers** on Play or in **Settings > Controls**. Pick a controller or
choose **Automatic**. Rumble defaults to On. DualSense and DualSense Edge adaptive triggers
and light bar default to **Game controlled**. They need write access to the controller's
`hidraw` device. Bluetooth lighting can still fail even when rumble and triggers work.

### Display and sound

- Choose a matching **Resolution** for 3:2 or ultrawide displays. The ultrawide HUD stays
  centered in a 16:9 area by default. **Screen edge** placement is experimental.
- **Minimap zoom** runs from 1 to 10. Level 5 keeps the original zoom. Under **Graphics >
  Effects**, you can turn off vignette, depth of field and heat haze separately. Restart
  after changing these settings.
- **Display > Window and overlays > Perf HUD background transparency** ranges from 0% to
  100%. The default is 10%. Text and graphs stay visible even at 100%.
- vkx play profiles decode Opus on a worker thread. **Sound and game > Audio buffer**
  defaults to 40 ms. Try 60 ms if sound crackles or 30 ms to reduce audio delay.

### Performance recording

Press **Shift+F7** during the scene you want to measure. Open **History > Performance** to
compare rendered and presented FPS, inspect stutters or export CSV or JSON. These timings
measure submissions to the display queue, not the full delay from input to the screen.

**Developer > Performance history** optionally keeps the last minute of timings for each run.
After 16 saved runs, move older histories out of the performance folder to resume automatic
recording. Manual Shift+F7 recordings still work.

### Saves and cheats

Close the game before you move saves.

Open **Saves** and click **Import saves…**. The launcher checks known locations for
larp, larp-xmem, Victory and VictoryX, then searches your home folder and mounted
drives. It shows the current folder and counts folders checked and save sets found.
You don't need an ID.

Select a source by build, location, save count and date. You can preview it while
the scan runs. **Cancel** stops the scan and keeps the results. **Scan again** starts
a fresh search. With **Choose folder…** you can pick a prefix, a build folder, the
data folder or the saves folder itself.

Click **Preview import**. Matching saves stay in place unless you choose to replace
them and preview again. Click **Import** to back up your current saves and copy the
new ones. To undo the import, select the `before-import` backup and click **Restore
chosen backup…**. Use **Back up now** to make a copy at any time while the game is closed.

Use **Export saves…** to copy saves to another build. larp, Victory and VictoryX
use the same save format. Pick the build to choose its folder in a Wine or Proton
prefix with one user. You can also export to an ordinary folder or directly to the
other build's data folder. Only save containers transfer.

The ZIP option keeps native containers and a manifest for storage. It's not a Victory
sharing ZIP. Export never replaces an existing saves folder or ZIP.

To use single-player cheats, enable **Settings > Sound and game > Cheats** before starting.
The cheats are the last page of the **F10** menu. Navigate with the arrows,
Enter and Escape. A controller works too: Start and View together open the menu, the d-pad
moves, LB and RB change the page, A is Enter and B is Escape. **Some changes, including money, can persist in a save.**

**Settings > Sound and game > Starting weather** holds Sunny, Clear, Cloudy, Overcast, Rain or
Fog from the start of each game you load. The default, Live, leaves the weather to the game's
forecast. Missions can still change it. With Cheats on, the cheats menu has a **Weather** row:
Left and Right choose, Enter sets it, and Live hands the weather back to the forecast.

### Scripting

Lua scripts can set the time and the weather, move the player, fly cameras along paths, thin
out traffic, read the pad and run benchmarks. When a script ends, fails or is stopped, the game
undoes its changes.

With Cheats on, the first row of the F10 Cheats page is the **Lua console**. Type a line of Lua
and press Enter. `help` lists the library, `help("world")` one part and `help("world.weather")`
one function. The **Scripts** row starts the files in your scripts folder and the examples.

From a terminal, start the game with `./run.sh --play --script-console` and send it a script
from a second terminal with `./run.sh --script-start show.lua`. The launcher's **About >
Scripting** page lists every option and explains how to write a script. The source tree's
`nativ64/docs/scripting.md` describes the whole library.

### Mods

The **Mods** page loads mods built on [VISE](https://github.com/letilav0/VISE). The launcher
includes VISE, built from its source with our Linux port, so there is nothing to download. Turn
on **Mods**, click **Add mod…** and pick a Luau script (`.luau`), a Linux plugin (`.so`) or a
mod's `.zip` or `.tar.gz`. Windows plugins (`.asi`) don't load on Linux. Mods run inside the
game with its access, so add only mods you trust.

In the game, **Insert** opens VISE's menu and overlay, and **`** (the key left of 1) its
console. The **Villain Wear** row adds [Villain Wear](https://github.com/Villain-GH/Villain-Wear),
a studio for outfits, hair, face and body (F5 in the game), and optionally its adult add-on
[NSFWear](https://github.com/Villain-GH/NSFWear). The launcher's guide,
`nativ64/docs/launcher.md`, has the details.

### Owned products

The **Owned products** page starts empty. Enter Store product IDs for add-ons you own,
one per line or separated by commas, then click **Save product IDs**. vkx uses this local list. The launcher supplies no IDs and doesn't install or download content.

## Reporting a problem

### RTX 30 and 40 series reports

**Please send logs from `RTX 30/40 diagnostics`, even if the run succeeds.** This is
the first profile to use for black screens, crashes, freezes or missing graphics on these
cards. It runs at native 1080p in SDR without frame generation.

1. On **Play**, select **NVIDIA**. Choose `RTX 30/40 diagnostics` and
   click **Load**. You don't need to add any Extra variables.
2. Run **Prepare**, then **Play**. Keep the shader cache. Try the same save or scene.
3. After the run, **before starting another**, click **Zip logs for a report** on Play.
   Review the ZIP and attach it to the relevant issue or open a new one.
4. Include your GPU model, driver version, system RAM, ReBAR status, how long you played,
   how far you got and what happened. Then load your normal play profile again.

Use `RTX 30/40 shader diagnostics` **only for a follow-up** if the first log is
inconclusive. Run Prepare again and repeat the same scene. The extra shader and synchronization
checks can change the result and use much more memory. If the first profile runs out of RAM,
try your normal play profile with **Settings > Developer > GPU breadcrumbs > Full** instead.

### Other reports

- **Radeon:** load `AMD diagnostics`. **Other GeForce cards:** load `Diagnostics`.
- **Distorted audio:** keep your usual profile and enable **Sound and game > Audio clipping
  diagnostics**. Note when the distortion starts. The meter logs levels, not audio.
- **Stops while streaming geometry:** enable **Developer > GPU resource history** with
  your normal profile. This changes batching and can affect timing.

Restart, reproduce once and zip the logs before another run. Turn off the extra checks or
reload your play profile afterwards. The two targeted checks are off in normal play.

**Maintenance > Hardware** shows what vkx sees on your card: memory, Resizable BAR, queues,
the features vkx needs and the defaults for that card. Issue reports include it.

**Preview issue report** lets you review and copy the report. Opening the issue form does
not upload anything. The ZIP masks your username and home path and excludes saves,
screenshots and your owned product list. Review it before attaching it yourself.

## Known issues

| Symptom | What to try |
| --- | --- |
| Black menus or missing graphics on RTX 30/40 | Collect [diagnostics](#rtx-30-and-40-series-reports) and attach them to an issue. |
| `ReBAR placement failed` before the first frame | 1.7.1 and 1.7.5 fix the causes seen on an RTX 3090 with driver 595. Keep full ReBAR enabled if available. If it still happens, open an issue with the log ZIP. |
| Square shadows | Remove conflicting Extra variables, then report it with your logs. |
| The whole desktop freezes, often when the game closes, on NVIDIA 620 drivers | This is a bug in NVIDIA's 620 kernel modules. When video memory is nearly full, a failed mapping leaves the driver's bookkeeping wrong, and freeing that memory later can lock up the desktop. The kernel log shows `Failed to insert new mapping node` first, and the Play page says so after such a run. NVIDIA has a fix under review: [open-gpu-kernel-modules pull request 1542](https://github.com/NVIDIA/open-gpu-kernel-modules/pull/1542). Settings: Auto or a lighter preset leaves more video memory free, which makes it rarer. The log ZIP carries the driver's kernel messages. |
| The Cached Textures page shows the open-file limit in orange | Your system allows the game fewer than 8192 open files. The page shows two ways to raise the limit. Until then, the game keeps fewer cached-texture files open. |
| Hitches on the first visit to a scene | Run Prepare again after playing. A driver may still need to build new pipelines during play. |
| Stutters with FSR 4 (experimental) | Select FSR 3.1 directly to compare without the model. |
| Swaying leaves flash with DLSS or FSR 4 (experimental) below 100% render scale | DLSS now uses model E there by default. Use DLAA, FSR 3.1 or a higher render scale. See the [release notes](RELEASE-NOTES.md#dlss-and-fsr-4-are-still-being-refined). |
| Uneven frame times at a steady 60 fps | Turn on VRR for the screen. Without VRR, set **VSync** to On or pick a refresh rate that is a multiple of 60. |
| Stretched HUD at the edges of an ultrawide display | Return to the centered HUD layout. |
| X11 window problems | We haven't tested gameplay on a real Xorg session. On Wayland, remove any forced X11 backend. |

## Command-line options

These examples use the tarball or a staged source build. With the AppImage, replace
`./run.sh` with `./nativ64-linux-1.8.5-x86_64.AppImage`.

| Command | What it does |
| --- | --- |
| `./run.sh --self-check` | Check the package without reading game files. |
| `./run.sh --check --game-dir /path/to/game` | Check imports without executing game code. The folder override applies to this call only. |
| `./run.sh --presets` | List the profiles. |
| `./run.sh --print-env` | Inspect settings for the next run. |
| `./run.sh --prepare` | Build the cache without starting the game. |
| `./run.sh --play` | Start without the launcher window. |
| `./run.sh --import-saves` | List sources. Add `--scan-deep` to check other drives. |
| `./run.sh --import-saves SRC --dry-run` | Preview a folder. Omit `--dry-run` to import. Add `--overwrite` to replace matching saves. |
| `./run.sh --export-saves DIR` | Export to a folder or prefix. For a prefix, add `--save-family victory` or `--save-family victoryx` instead of the default larp. |
| `./run.sh --export-zip FILE.zip` | Pack native saves and a manifest. |
| `./run.sh --backup-saves` | Back up current saves. |
| `./run.sh --list-backups` | List backup names. |
| `./run.sh --restore-saves NAME` | Back up current saves and restore a listed backup without prompting. |
| `./run.sh --zip-logs` | Pack the latest run's logs. |
| `./run.sh --help` | List all options. |

To change profiles, run the command for **one** card. `--load-preset` and `--card` save
your choice even with `--print-env`.

- Radeon: `./run.sh --load-preset "AMD 1080p" --card amd --print-env`
- GeForce: `./run.sh --load-preset "1440p DLSS" --card nvidia --print-env`

### Settings, caches and updates

| Default location | Contents |
| --- | --- |
| `~/.config/nativ64-launcher/` | Settings, presets and `config.toml` |
| `~/.cache/nativ64/vkx-pipelines/` | vkx pipeline cache and recorded descriptions |
| `~/.local/state/nativ64-launcher/` | Run logs and history |
| `~/.local/share/nativ64/` | Saves, backups and optional local runtimes |

The folder picker writes `game_dir` to `config.toml`. Leave `card_amd` and `card_nvidia`
unset unless you need to distinguish multiple cards from the same vendor. The launcher
uses Linux DRM and, when available, libdrm's `amdgpu.ids` to distinguish Radeon models
that share a PCI ID. The source repository's `nativ64/docs/launcher.md` covers manual card
selection, controller options, save imports and troubleshooting.

In **Help**, click **Check for updates**. Stable releases are the default. Select **Include
prereleases** to see test builds. Downloads and installation are manual. Unpack a new
tarball beside the old one or download the new AppImage. Settings, caches and saves live
outside the installation. Run `--install-desktop-entry` again if the launcher path changes.

## How it works

`nativ64-run` maps the Windows PE executable, links its imports and handles exceptions.
The CPU runs the game's own instructions. Rust implementations supply memory, threads,
files, input, audio and console services. vkx turns the graphics commands and shaders into Vulkan.

```mermaid
flowchart TD
    files["Game files"] --> loader["nativ64-run"]
    loader --> title["Game code running on Linux"]
    title --> host["System services: files, threads, input, sound"]
    title --> vkx["vkx: console D3D12 and shaders to Vulkan"]
    vkx --> gpu["Vulkan driver and GPU"]
```

## Build from source

You don't need to build from source to use a release. From the repository root:

```sh
./build.sh check
JOBS=8 ./build.sh
./run.sh --self-check
./run.sh
```

`./build.sh check` lists missing tools and package names for Arch, Fedora and Debian/Ubuntu.
You'll need Rust via rustup or a recent system toolchain, C and C++ compilers including
Clang, Ninja, CMake, Git, curl, patch, binutils, pkg-config, Python 3.11+, glslang, glslc, `spirv-val`,
and development packages for Vulkan, SDL3, zlib, zstd and liburing. The GUI needs PySide6.

`build.sh` checks or installs the pinned Rust toolchain and fetches the DLSS and FidelityFX
SDKs and DXC, which compiles the frame generation shaders at build time. It builds vkx with
NGX and GPUOpen frame generation, builds the runner and tests the FSR sidecar. It stages the
result in `build/stage/` without reading game files. Run `./build.sh --help` for local
dependency overrides.

### Optional build inputs

The source tree contains the integrations, not every runtime file in a release. To reuse
matching files from a trusted unpacked release, set these variables **before** building:

| Variable | Input |
| --- | --- |
| `FSR4_ASSETS` | Absolute path to `lib/fsr4/assets/` for FSR 4 (experimental). Without the models, use FSR 3.1. |
| `NATIV64_PROVIDER_STAGE` | Parent of `xess/`, `xefg/`, `d4r/`, `radeon-fg/` and `anr-fg/`, each with `SHA256SUMS`. In a release this is `nativ64/target/larp/release/lib/`. |
| `NATIV64_PROVIDER_NOTICES` | Matching licence directory, required when staging those providers. |
| `NATIV64_RELEASE_PROJECT` | Project HTTPS URL for update checks and issue links. |

The build stages DLSS SR, FG and ray reconstruction from the NVIDIA SDK. It never stages
`nvngx_dlssnr.dll`. Packaging requires the complete `FSR4_ASSETS` set even though a
source build can run without it. Run `./package.sh` for the tarball, then `./appimage.sh`
for the AppImage. Both use generic x86-64 Arch packages for bundled system libraries rather than
copying the build machine's libraries. The AppImage step requires `mksquashfs`. Both outputs
go in `dist/`. See [licences](LICENSES.md) before redistributing binaries.

## Repository layout

| Folder | Contents |
| --- | --- |
| `nativ64/` | Rust loader, system services, renderer bindings and Python/Qt launcher |
| `vkx-native/` | Direct Vulkan renderer and shader translator, built as `libvkx.a` |
| `fsr4-sidecar/` | Vulkan provider for FSR 4 (experimental) |
| `scripts/`, `packaging/` | Runtime wrappers, dependencies and release files |

## Licences

Code copied from larp uses GPL-3.0-or-later. Other components retain their own
licences. NGX is proprietary. See [LICENSES.md](LICENSES.md) for component terms and notices.

## Credits

- **Nyutt** for the local shadow atlas and reflection hit-distance fixes in PRs #11 and #12.
- **Rollins** for the frame generation fixes.
- **byte** for the initial GeForce RTX 30 and 40 series progress.
- [Ybucaille/nativ64](https://github.com/Ybucaille/nativ64) for the original loader and system services.
- The author of the shared C++ port for the vkx renderer, translator, host core and custom shaders.
- The PengVIn mod menu and sov87's larp-weather-fix for the weather calls behind
  **Starting weather**, the Weather cheat and the weather fixes.
- [VIctory](https://github.com/Marvisak/VIctory) and its forks, and
  [larp](https://git.gtahub.st/gamingwithhomie69/larpcity), its contributors and its AMD fork. larp was
  this port's renderer up to 1.7.0, and its texture, audio and save code still runs here.
- [vkd3d-proton](https://github.com/HansKristian-Work/vkd3d-proton) and
  [dxil-spirv](https://github.com/HansKristian-Work/dxil-spirv), which larp used up to 1.7.0.
- Microsoft's [DirectX Shader Compiler](https://github.com/microsoft/DirectXShaderCompiler).
- [VISE](https://github.com/letilav0/VISE) by letilav0, and [Villain Wear](https://github.com/Villain-GH/Villain-Wear)
  and [NSFWear](https://github.com/Villain-GH/NSFWear) by Villain-GH, which the launcher includes.
- **DES** for Lua scripting, its function tables and the faster texture unpacking.
- **kaptan_gofret** for the launcher's look, themes and benchmark comparison in PR #49.
- **PengVIn** for the Radeon work vkx's Anti-Lag pacer and RADV changes learned from.

Thanks to everyone who tested builds, shared logs and helped narrow down problems across different hardware.
