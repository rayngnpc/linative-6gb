# Licences

Code copied from larp uses GPL-3.0-or-later. That is `nativ64/crates/nativ64-title/` and a few
files elsewhere in nativ64, and it makes the runner GPL-3.0-or-later as a whole. The NGX library
linked by the build is proprietary. Do not assume the GPL grants rights to redistribute NGX.
Section 4(e) of the NVIDIA RTX SDKs licence restricts use with open source licences.
Review the terms before distributing a linked binary.

| Folder | Licence of the files there | Licence files |
| --- | --- | --- |
| `nativ64/crates/nativ64-title/` (title support ported from larp: hooks, tables, texture and audio formats) | GPL-3.0-or-later | `LICENSE` |
| `nativ64/crates/nativ64-title/src/formats/xma.rs`, `src/formats/xma/tables.rs` | FFmpeg WMA Pro, LGPL-2.1-or-later, used here under GPL-3.0-or-later | file headers |
| `nativ64/crates/nativ64-vkx/src/bcpack.rs` and `bcpack-tables.bin` (texture unpacking, from larp) | GPL-3.0-or-later | `LICENSE` |
| `nativ64/` (the other crates and the launcher) | MIT OR Apache-2.0, with files that hold code copied from larp under GPL-3.0-or-later | `nativ64/LICENSE-MIT`, `nativ64/LICENSE-APACHE`, `nativ64/THIRD_PARTY.md` |
| `vkx-native/` (the donated vkx renderer) | Donated by the shared port's author; no separate licence file. Built into `libvkx.a` and linked into the GPL-3.0-or-later runner. | provenance in the tree's notes |
| `vkx-native/sdk/fsr-compat/` (FSR 3.1 and Vulkan backend compatibility, from larp's FSR integration) | MIT, from AMD | `sdk/fsr-compat/LICENSE-AMD` |
| `vkx-native/sdk/sr/` and `vkx-native/tools/sr_shaders.py` (FSR 3.1 upscaling glue, from larp's FSR integration) | GPL-3.0-or-later | `LICENSE` |
| NVIDIA DLSS SDK v310.9.16 (build input) | NVIDIA RTX SDKs licence, not GPL. The build uses NGX headers and links `libnvsdk_ngx.a`. | SDK `LICENSE.txt` |
| FidelityFX SDK v2.4.0 (build input) | MIT for the FSR 3 and Vulkan backend sources. Other SDK files have separate terms. | SDK `Kits/FidelityFX/docs/license.md` and `3rdpartynotice.md` |
| `vkx-native/third_party/imgui/` (Dear ImGui 1.91.6, the in-game interface mods draw on) | MIT | `third_party/imgui/LICENSE.txt` |
| `vkx-native/third_party/stb/stb_image.h` (stb_image 2.30, pictures for mods) | Public domain or MIT, your choice | the end of the file |
| `nativ64/tools/mods/` (the build script of the included mods, our VISE patches) | `build-mods.sh`: MIT OR Apache-2.0. The patches in `vise/`: MIT, like VISE | `nativ64/LICENSE-MIT`, `nativ64/LICENSE-APACHE` |
| `build.sh`, `package.sh`, `run.sh`, `scripts/`, `packaging/` | GPL-3.0-or-later | `LICENSE` |

What `build.sh` downloads and the release tarball carries, each under its own licence (the
texts are in the tarball's `licenses/` folder):

- the DLSS feature libraries (SR/FG/RR) in `lib/dlss/`, from the NVIDIA DLSS SDK v310.9.16,
  under the NVIDIA RTX SDKs licence (`licenses/NVIDIA-RTX-SDK.txt`): redistributed as object
  code incorporated in this application, not as a stand-alone product. DLSS 5's
  `nvngx_dlssnr.dll` is not bundled. It is a user drop-in (see the README)
- the DirectX Shader Compiler, release v1.9.2609, a build tool only: it compiles the frame
  generation shaders. The release carries none of its files:
  <https://github.com/microsoft/DirectXShaderCompiler>
- the Rust crates of `Cargo.lock`, each under its own licence (MIT or Apache-2.0 for most)
- the GCC C++ runtime (`libstdc++`, `libgcc_s`), GPL-3.0 with the GCC Runtime Library
  Exception
- libdeflate 1.27 (MIT) and Lua 5.4.9 (MIT), compiled from their crates' C sources and linked
  into the runner. Their license texts are in `licenses/nativ64-THIRD_PARTY.md`
- VISE 0.9.0 (MIT) in `mods/vise`, built from its source with the patches in
  `nativ64/tools/mods/vise/`: <https://github.com/letilav0/VISE> (`licenses/VISE-MIT.txt`). It
  includes vehicle add-on code from zexrox's vise-forge (MIT,
  <https://github.com/zexrox/vise-forge>). Its
  Luau plugin carries Luau (MIT, `licenses/Luau-MIT.txt`, with Lua's part in
  `licenses/Luau-Lua-MIT.txt`), its menu Dear ImGui 1.91.6 (MIT, `licenses/DearImGui-MIT.txt`),
  and its core stb_image 2.30 (public domain or MIT)
- Villain Wear 0.2.1 in `mods/villain-wear` and NSFWear 0.2.0 in `mods/nsfwear`, both
  GPL-3.0-or-later (`licenses/VillainWear-GPL-3.0.txt`, `licenses/NSFWear-GPL-3.0.txt`, and
  Villain Wear's crate licences in `licenses/VillainWear-THIRD-PARTY-LICENSES.txt`). Their
  sources: <https://github.com/Villain-GH/Villain-Wear/releases/tag/v0.2.1> and
  <https://github.com/Villain-GH/NSFWear/tree/v0.2.0>. Villain Wear's item pictures are not in
  the release. The launcher downloads them from Villain Wear's asset repository when you ask
- a cut of DejaVu Sans Bold for the button prompts' labels, built into the runner, under the
  Bitstream Vera and Arev font licenses (`licenses/DejaVu-LICENSE.txt`)

Up to 1.7.0 the release also carried the larp renderer, vkd3d-proton, dxil-spirv, larp's
replacement shaders and DXC's library. Since 1.7.1 it carries none of them.

## Bundled FSR 4 (experimental) provider and assets

The sidecar adapts fsr4-vk code under GPL-3.0-only. The full text is in
`fsr4-sidecar/LICENSE` in the tree and `licenses/fsr4-sidecar-GPL-3.0.txt` in the release.
The model weights and converted shaders come from `amd_fidelityfx_upscaler_dx12.dll`
version 4.1.1.2740, SHA-256 `d0dcccc74a43c44ba435b7a369b456e0970d8a4464e4bd683119b374f2c9fb46`.
FidelityFX SDK 2.3.0 at `60f4ea81909200d8542eca14dccb2628b763a9a3` lists
that DLL among its MIT exceptions. See the [AMD notice](licenses/AMD-FidelityFX-SDK-MIT.md)
and [complete SDK terms](licenses/AMD-FidelityFX-SDK-license.md).

The release carries prepared runtime payloads, not the DLL. The public tree builds the
provider but does not extract or convert the DLL. To repackage, use this release's
`lib/fsr4/assets` as the build input. `lib/fsr4/assets.sha256` lists each stored file;
the sidecar's compiled catalog maps shader requests to those files and checks hashes
when it loads them. AMD does not sponsor this project.

## Bundled vkx renderer and the DLSS 5 drop-in

The vkx renderer (`vkx-native/`) is donated code, built into `libvkx.a` and linked into the
runner. The release bundles the libraries it needs beyond glibc and the driver in `lib/deps/`:
SDL3 (zlib), libzstd (BSD-3-Clause/GPL-2.0 dual), liburing (MIT/LGPL-2.1 dual) and the C++
runtime. The build also uses glslc (Apache-2.0) at build time.

NVIDIA's DLSS 5 neural rendering library (`nvngx_dlssnr.dll`) is **not** bundled: it is
NVIDIA's proprietary binary with no redistribution licence. It is a user drop-in (see the
README); `package.sh` refuses to package it. The NGX static library linked at build time is
under the NVIDIA RTX SDKs licence above.

No game files, console system files or anything extracted from them are part of this
repository or of the release.

## The AppImage's system components

The AppImage holds the tarball's files plus components from Arch Linux packages that a tarball
leaves to the system: glibc (LGPL-2.1-or-later), Python (PSF-2.0), Qt 6 and PySide6
(LGPL-3.0-only), the Khronos Vulkan loader (Apache-2.0), SDL3 (Zlib), ICU, HarfBuzz, FreeType,
fontconfig, GLib, libxcb, Wayland, xkbcommon, OpenSSL and the other libraries they load. The
image keeps each package's licence files in its `licenses/` folder; `--appimage-extract` unpacks
them. Their source code is Arch Linux's, at the versions BUILD-INFO inside the image lists.

## Optional rendering providers

The binary release includes the unmodified Intel XeSS SDK 3.0.2 runtimes
`libxess.dll` and `libxess_fg.dll`. See `licenses/Intel-XeSS-LICENSE.txt` and
`licenses/Intel-XeSS-third-party-programs.txt`. The Vulkan interpolation data is
packaged separately from the Intel binaries. It is not part of the Intel SDK license.

The native Radeon integrations use d4r and dlssg-amd. See `licenses/d4r/` and
`licenses/dlssg-amd/` in the package for upstream notices. The GPUOpen frame generation
code uses the FidelityFX SDK terms listed above. Distribution of provider binaries,
model data and compiled caches is separate from the source code license. Do not assume
that permission to redistribute source covers any of these files.

ANR FG V.B20 (Apex Neural Rendering frame generation) is included unmodified in
`lib/anr-fg/`: `nvngx_dlssg.dll`, its INI, two JSON tables and 26 data packs. It comes from
the `anr-fg-V.B20-addon.zip` asset of <https://github.com/apex-compute/ANR/releases/tag/FG-V.B20>
(SHA-256 `750885d982b0e58e815004da698999f3b85f20c84a28c33cc15ae54e555f70ae`) and is
redistributed with Apex Neural Rendering's permission. The archive's installer scripts are
not included. See `licenses/anr-fg-NOTICE.txt` and `licenses/anr-fg-README.txt`.
