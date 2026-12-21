"""Build the native preset M Vulkan library from a pinned d4r source archive.

Run with python3 -I build.py SOURCE.tar.gz OUTPUT_DIRECTORY. No download,
Proton, model capture, SDK installation or game input is involved here.
"""
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import tempfile

REVISION = 'e57ad1d69ae4d7a1b2b7e138073076c2d82dfe8b'
SHA256 = 'd7fb70b83a151d9ffcf2d81516fb8c2ae7d70f0943a0cb16ee25d0cda61fe949'
SOURCES = ('runtime.cpp', 'k_frame.cpp', 'game.cpp', 'game_m.cpp', 'capi.cpp')

# Keep the requested wave size. Only kernels that actually need subgroup
# operations need the additional full-subgroups guarantee. The 2D post and
# downsample shaders have X=16 or 8 and cannot legally request this flag
# for waves of 32 or 64 (VUID-VkPipelineShaderStageCreateInfo-pNext-02757).
FULL_GROUPS = '''        VkPipelineShaderStageCreateFlags subgroupFlags = 0;
        for (size_t i = 5; i < code.size();) {
            const size_t words = code[i] >> 16;
            if (!words || words > code.size() - i) throw std::runtime_error("bad SPIR-V instruction: " + file);
            if ((code[i] & 65535) != 17) break; // OpCapability declarations come first
            if (words == 2 && code[i+1] >= 61 && code[i+1] <= 68)
                subgroupFlags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
            i += words;
        }
'''


def build(archive, output):
    output.mkdir(parents=True, exist_ok=True)
    target = output / 'libd4r_engine.so'
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=output) as temp, archive.open('rb') as raw:
        work = Path(temp)
        if hashlib.file_digest(raw, 'sha256').hexdigest() != SHA256:
            raise ValueError(f'expected the source archive for d4r {REVISION}')
        raw.seek(0)
        with tarfile.open(fileobj=raw, mode='r:gz') as tar:
            for entry in tar:
                path = PurePosixPath(entry.name)
                if path.parts[:2] != (f'd4r-{REVISION}', 'engine') or not entry.isfile():
                    continue
                if path.suffix not in ('.h', '.hpp', '.inc') and path.name not in SOURCES:
                    continue
                if '..' in path.parts or entry.size > 16 << 20:
                    raise ValueError('unexpected source entry')
                dst = work.joinpath(*path.parts[2:])
                dst.parent.mkdir(parents=True, exist_ok=True)
                with dst.open('xb') as f:
                    f.write(tar.extractfile(entry).read())
        runtime = work / 'runtime.cpp'
        text = runtime.read_text()
        marker = '        VkShaderModuleCreateInfo si{'
        flag = 'VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT, VK_SHADER_STAGE_COMPUTE_BIT'
        if text.count(marker) != 1 or text.count(flag) != 1:
            raise ValueError('unexpected compute pipeline initialization')
        runtime.write_text(text.replace(flag, 'subgroupFlags, VK_SHADER_STAGE_COMPUTE_BIT')
                           .replace(marker, FULL_GROUPS + marker))
        # Export only the C adapter. Discard unused RR, K, E and HIP paths.
        exports = work / 'exports'
        exports.write_text('{ global: d4r_m_*; local: *; };\n')
        binary = work / target.name
        subprocess.run(['g++', '-std=c++20', '-O3', '-fPIC', '-shared', '-fdata-sections', '-ffunction-sections',
                        '-Wl,--gc-sections,-z,defs,-z,relro,-z,now', '-Xlinker', '--version-script=' + str(exports),
                        *(str(work / name) for name in SOURCES), '-lvulkan', '-o', str(binary)], check=True)
        target.hardlink_to(binary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    build(args.archive.resolve(), args.output.resolve())
