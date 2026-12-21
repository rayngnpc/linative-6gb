# nativ64 for Linux

**Version 1.8.5** runs an Xbox Series title directly on Linux. You supply the unpacked
game files. You don't need Wine, Proton, a VM or a source build.

**Mods.** The launcher includes the script extender VISE, with its menu and console, and the
outfit studio Villain Wear. Add mods on the Mods page. Radeon users: run Prepare once after
updating. **GeForce RTX 30 and 40 series support is
alpha.**
Please send [diagnostic logs](#reporting-a-problem), even if your run succeeds.

## Requirements

Use an x86-64-v3 CPU, a current graphics driver, Wayland or Xorg, and PipeWire or PulseAudio.
For vkx, check for Vulkan 1.4 and `VK_EXT_descriptor_heap`. Use Mesa RADV on Radeon.
We recommend 16 GB of VRAM and 32 GB of system RAM.

- **AppImage:** includes glibc, Python, PySide6, Qt and the Vulkan loader. Use FUSE 3 or
  launch with `--appimage-extract-and-run`.
- **Tarball:** needs glibc 2.44 or newer, a current Vulkan loader, Python 3.11 or newer and
  PySide6 for the launcher window. `ldd --version` shows your glibc version. The command
  line works without PySide6.

If the window won't open, run `./run.sh --self-check` from the unpacked folder. With the
AppImage, use `./nativ64-linux-1.8.5-x86_64.AppImage --self-check` instead. This checks
dependencies and lists detected graphics cards without reading game files.

## Quick start

1. Open the AppImage or run `./run.sh` in the unpacked folder. On **Play**, click
   **Choose game folder…** and select the folder containing `MicrosoftGame.config`.
2. Select your **Graphics card**. Choose a profile and click **Load**. Start with
   `AMD 1080p` on Radeon, `1440p DLSS` on RTX 50, or `1080p native` on RTX 30/40.
3. Open **Prepare** in the sidebar and click **Prepare** to build the shader cache. This is
   optional for normal play. Repeat after changing cards, drivers or shader sources.
4. Return to **Play** and click **Play**. The first launch can take several minutes while
   shaders and pipelines build.

The [profile guide](GUIDE.md#choosing-settings-for-your-hardware) compares native rendering,
upscaling and experimental frame generation. vkx translates the game's shaders on every
card. The release includes the upscaling and generation
runtimes except for the [DLSS 5 neural rendering file](GUIDE.md#dlss-5-neural-rendering-drop-in).

## Controls and settings

**Menu and HUD scaling** defaults to **On: fit to screen** in every profile.
This was called **4K interface** in 1.5.5. To get larger menus at 1080p or 1440p, choose
**Off: unscaled** under **Settings > Graphics > vkx** and restart the game.
You don't need to rebuild the shader cache. See [Menu and HUD scaling](GUIDE.md#menu-and-hud-scaling).

- **F9** cycles the performance overlay. **Shift+F7** records up to 30 seconds of frame
  timings. Open **History > Performance** to review or export the recording.
- Direct mouse camera defaults to On. Press **F11** to release the mouse and **F10** for the
  in-game settings menu. Controller detection and feedback are under **Settings > Controls**.
- **Saves** imports saves from a Wine prefix. Preview the destination before replacing a save.
- **Owned products** starts empty. Enter only IDs for add-ons you own. The list stays local.
- **Help > Check for updates** checks stable releases by default. Installation is manual.
  Settings, saves and caches live [outside the installation](GUIDE.md#settings-caches-and-updates).

## Reporting a problem

**RTX 30/40:** select **NVIDIA** on Play, load `RTX 30/40 diagnostics`,
run **Prepare**, then **Play**. Keep your shader cache. Try the same save or scene.
Use `RTX 30/40 shader diagnostics` only for a follow-up and run Prepare again first.

For other reports, load `AMD diagnostics` on Radeon or `Diagnostics` on NVIDIA.

Before starting another run, click **Zip logs for a report** on Play. Review the ZIP before
attaching it to an issue. Include the GPU model, driver, RAM, ReBAR status, time played and
what happened. The launcher doesn't upload logs. Return to a normal play profile afterwards.

See the [full guide](GUIDE.md), [known issues](GUIDE.md#known-issues),
[release notes](RELEASE-NOTES.md) and [licences](LICENSES.md). Run `./run.sh --help` for
command-line options.
