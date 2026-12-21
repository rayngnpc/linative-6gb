"""Build an isolated GPUOpen 2.4 frame generation object and motion test. No SDK files copied into the tree."""
import argparse
import re
from pathlib import Path
import subprocess
import tempfile
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('sdk', type=Path, help='Kits/FidelityFX from SDK 2.4.0')
    parser.add_argument('compat', type=Path, help='shared fsr-vk Linux headers and sdk.patch')
    parser.add_argument('out', type=Path, help='new build directory')
    parser.add_argument('--dxc', default='dxc')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    sdk, compat, out = (x.resolve() for x in (args.sdk, args.compat, args.out))
    out.mkdir(mode=0o700, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out, prefix='stage-') as name:
        stage = Path(name)
        build(root, sdk, compat, stage, args.dxc)
        for artifact in ('motion', 'vkx_amd_fg.o'):
            (stage / artifact).replace(out / artifact)


def build(root, sdk, compat, out, dxc):
    headers = out / 'permutations'
    subprocess.run([sys.executable, '-I', root / 'tools/fg_shaders.py', sdk, headers, dxc,
                    '--jobs', '6'], check=True)

    # Reuse Linux portability and descriptor recording fixes, not SR's special
    # image ownership model. FI and optical flow share resources between contexts,
    # so the regular SDK dynamic registration path has to create their views.
    original = (sdk / 'backend/vk/ffx_vk.cpp').read_text()
    vk = out / 'fg_vk.cpp'
    vk.write_text(original)
    changes = (compat / 'sdk.patch').read_text().split('--- upscalers/', 1)[0]
    subprocess.run(['patch', '--batch', '--fuzz=0', '--forward', vk], input=changes, text=True, check=True)
    patched = vk.read_text()
    start = '    backendResource->borrowedView = larpFsrBorrowedView('
    dynamic = '    // the first call of RegisterResource can be identified'
    end = 'FfxApiResource GetResourceVK(FfxInterface* backendInterface, FfxResourceInternal inResource)\n{'
    if any(text.count(mark) != 1 for text, mark in ((patched, start), (original, dynamic),
                                                   (original, end), (patched, end))):
        raise ValueError('unexpected SDK resource registration implementation')
    backend = (patched[:patched.index(start)] + '    backendResource->borrowedView = VK_NULL_HANDLE;\n'
               + original[original.index(dynamic):original.index(end)] + patched[patched.index(end):])
    # FI registers twice per frame. The SDK's unregister-based clock would
    # destroy views two frames too early. Reclaim only a retired host lease.
    rotate = ('    effectContext.frameIndex = (effectContext.frameIndex + 1) % FFX_MAX_QUEUED_FRAMES;\n'
              '    destroyDynamicViews(backendContext, effectContextId, effectContext.frameIndex);')
    if backend.count(rotate) != 1:
        raise ValueError('unexpected SDK view ring')
    backend = backend.replace(rotate, '') + """
void vkx_fg_begin_slot(FfxInterface* api, uint32_t slot) {
    auto* ctx = static_cast<BackendContext_VK*>(api->scratchBuffer);
    // One effect per interface, always context zero.
    destroyDynamicViews(ctx, 0, slot);
    ctx->pEffectContexts[0].frameIndex = slot;
}
"""
    vk.write_text(backend)
    common = ['-std=c++20', '-O2', '-fPIC', '-ffunction-sections', '-fdata-sections']
    flags = ['-DfsrRecording=vkxFgRecording', '-I', root / 'host', '-Wno-narrowing', '-include', compat / 'host.h', '-I', compat, '-I', sdk,
             '-I', sdk / 'backend/vk', '-I', headers, '-I', sdk / 'framegeneration/fsr3/internal']
    objects = []
    src = Path(__file__).resolve().parent
    components = [sdk / 'framegeneration/fsr3/internal' / f'ffx_{effect}{suffix}.cpp'
                  for effect in ('frameinterpolation', 'opticalflow') for suffix in ('', '_shaderblobs')]
    shared = [sdk / 'api/internal' / f'ffx_{name}.cpp' for name in ('object_management', 'assert', 'message')]
    for unit in [vk, *components, *shared, src / 'sdk.cpp']:
        # These SDK paths otherwise continue after a failed image registration,
        # potentially binding a nonexistent view. Fail the current recording.
        if unit.stem in ('ffx_frameinterpolation', 'ffx_opticalflow'):
            source, changed = re.subn(
                r'(?m)^([ \t]*)(context(?:Private)?->contextDescription\.backendInterface\.fp(?:RegisterResource|UnregisterResources|ExecuteGpuJobs)\([^;]*\));',
                r'\1FFX_VALIDATE(\2);', unit.read_text())
            if changed != (19 if unit.stem == 'ffx_frameinterpolation' else 4):
                raise ValueError(f'Unexpected registration calls in {unit.name}: {changed}')
            flags.extend(['-I', unit.parent])
            unit = out / unit.name
            unit.write_text(source)
        obj = out / (unit.stem + '.o')
        subprocess.run(['g++', *common, *flags, '-c', unit, '-o', obj], check=True)
        objects.append(obj)
    # The SR and FG Vulkan backends use different view lifetimes. Link FG
    # privately, keeping just the three host entry points globally visible.
    exports = ('vkx_ffx_create', 'vkx_ffx_record', 'vkx_ffx_destroy')
    subprocess.run(['ld', '-r', '--force-group-allocation', '--gc-sections', *['-u' + x for x in exports], *objects,
                    '-o', out / 'linked.o'], check=True)
    subprocess.run(['objcopy', *['--keep-global-symbol=' + x for x in exports],
                    out / 'linked.o', out / 'vkx_amd_fg.o'], check=True)
    subprocess.run(['clang++', *common, '-DVKX_HAVE_AMD_FG=1', '-I', root / 'host',
                    root / 'tests/fidelityfx/motion.cpp', root / 'host/gfx/amd_fg.cpp', out / 'vkx_amd_fg.o',
                    '-Wl,--gc-sections', '-lvulkan', '-lz', '-o', out / 'motion'], check=True)


if __name__ == '__main__':
    main()
