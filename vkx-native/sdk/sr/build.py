"""Build the FidelityFX SDK 2.4 FSR 3.1 upscaler as one relocatable object for vkx (host/gfx/vk_fsr.cpp).

Ported from larp's fsr-vk (larp-native 21d12c97, crates/larp-gpu/fsr-vk: sr.cpp, build.rs, shaders.py), which the
runner linked while it carried larp. Like sdk/fg/build.py: no SDK file is copied into the tree, the SDK's own
symbols stay private to the object, and only the larp_fsr_* entry points are global.
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

EXPORTS = ('larp_fsr_create', 'larp_fsr_release', 'larp_fsr_eval', 'larp_fsr_memory')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('sdk', type=Path, help='Kits/FidelityFX from SDK 2.4.0')
    parser.add_argument('compat', type=Path, help='sdk/fsr-compat: Linux headers and sdk.patch')
    parser.add_argument('out', type=Path, help='build directory')
    parser.add_argument('--dxc', default='dxc')
    parser.add_argument('--jobs', default='6')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    sdk, compat, out = (x.resolve() for x in (args.sdk, args.compat, args.out))
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out, prefix='stage-') as name:
        stage = Path(name)
        build(root, sdk, compat, stage, args.dxc, args.jobs)
        (stage / 'vkx_fsr_sr.o').replace(out / 'vkx_fsr_sr.o')


def build(root, sdk, compat, out, dxc, jobs):
    if not (sdk / 'upscalers/fsr3/internal/ffx_fsr3upscaler.cpp').is_file():
        raise SystemExit(f'{sdk}: no FSR 3 upscaler sources (FidelityFX SDK 2.4.0 Kits/FidelityFX)')
    headers = out / 'sr-permutations'
    subprocess.run([sys.executable, '-I', root / 'tools/sr_shaders.py', sdk, headers, dxc, '--jobs', str(jobs)],
                   check=True)
    vk, core = 'backend/vk/ffx_vk.cpp', 'upscalers/fsr3/internal/ffx_fsr3upscaler.cpp'
    for src in (vk, core):
        (out / src).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(sdk / src, out / src)
    subprocess.run(['patch', '--batch', '--fuzz=0', '-p0', '-d', out, '-i', compat / 'sdk.patch'], check=True,
                   stdout=subprocess.DEVNULL)
    common = ['-std=c++20', '-O2', '-fPIC', '-ffunction-sections', '-fdata-sections', '-w']
    flags = ['-Wno-narrowing', '-include', compat / 'host.h', '-I', sdk, '-I', compat, '-I', headers,
             '-I', sdk / 'backend/vk', '-I', sdk / 'upscalers/fsr3/internal']
    units = [out / vk, out / core, sdk / 'upscalers/fsr3/internal/ffx_fsr3upscaler_shaderblobs.cpp',
             *[sdk / 'api/internal' / f'ffx_{n}.cpp' for n in ('object_management', 'assert', 'message')],
             Path(__file__).resolve().parent / 'sr.cpp']
    objects = []
    for i, unit in enumerate(units):
        obj = out / f'{i}-{unit.stem}.o'
        subprocess.run(['g++', *common, *flags, '-c', unit, '-o', obj], check=True)
        objects.append(obj)
    # The FG object (sdk/fg/build.py) carries its own patched copy of the same SDK files: keep this one's private.
    subprocess.run(['ld', '-r', '--force-group-allocation', '--gc-sections', *['-u' + x for x in EXPORTS],
                    *objects, '-o', out / 'linked.o'], check=True)
    subprocess.run(['objcopy', *['--keep-global-symbol=' + x for x in EXPORTS], out / 'linked.o',
                    out / 'vkx_fsr_sr.o'], check=True)


if __name__ == '__main__':
    main()
