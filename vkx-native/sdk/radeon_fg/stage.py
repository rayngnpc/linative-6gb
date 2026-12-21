"""Offline native DLSS-G staging. Run with python3 -I. No network or driver changes.

prepare only unpacks and patches the pinned source for inspection. build-reviewed
is a separate, explicit step: it compiles and executes the reviewed translator and
scanner, never the feature library. Keep its generated cache private to this host.
"""

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
# HoppCX/dlssg-amd, codeload tar.gz of this commit. Patch from PengVIn
# 4789c53c8975b27c14adad55cf7652ddd70f1866:patches/dlssg-amd-scalar-mma.patch (GPLv3).
REV = '784abb8c43f1d0086690fdb0406feb8958f9b88e'
ARCHIVE = '1cc1e92513c3a6bd0c64def7f62fdf1db530f322a6b8306fc1305df216c480ee'
PATCH = '92770e04b091e083b6135d034b82f0b24851d8b4f2f89b5912a7ae27b805598e'
# NVIDIA/DLSS 9981c6350dc58c0ce21f024fd65e31e851c31689, Linux_x86_64/rel, 310.9.16.
FEATURE = '574839cae01c835de4d5845c36ca9cf75361f8160bd52397142c36a24e29e6f7'
LICENSE = 'd4216e39ebef5f9b50a6712ebb37beeb5379862a67733a9999c651f21592aaf0'


def verify(path, expected):
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
            raise SystemExit(f'SHA-256 mismatch: {path.name}')


def prepare(args):
    patch = HERE / 'scalar-mma.patch'
    verify(args.archive, ARCHIVE)
    verify(patch, PATCH)
    root = args.source.resolve()
    root.mkdir(mode=0o700)
    with tarfile.open(args.archive, 'r:gz') as archive:
        for member in archive:
            name = Path(member.name).relative_to('dlssg-amd-' + REV)
            if not member.isfile() or '..' in name.parts:
                continue
            if name.parts[0] not in {'nvxrt', 'translator', 't1'} and str(name) not in {
                    'tools/dlssg-setup', 'LICENSE', 'NOTICE', 'README.md'}:
                continue
            dest = root / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            with archive.extractfile(member) as src, dest.open('xb') as dst:
                shutil.copyfileobj(src, dst)
    subprocess.run(['patch', '--batch', '--fuzz=0', '-p1', '-d', root, '-i', patch], check=True)
    print('Prepared source for review. No upstream tools were run.')


def build(args):
    if not (args.matrix or args.scalar_device):
        raise SystemExit('Specify --matrix for RDNA3/4 and/or --scalar-device PCI_ID for each RDNA2 adapter')
    if any(not 0 < dev <= 0xffff for dev in args.scalar_device):
        raise SystemExit('Expected an AMD PCI device ID, e.g. 0x73a5')
    verify(args.feature, FEATURE)
    verify(args.license, LICENSE)
    src = args.source.resolve(strict=True)
    dest = args.destination.resolve()
    if dest.exists() or dest.is_relative_to(src):
        raise SystemExit('Choose a new install directory outside the reviewed source')
    # The upstream cache builder expects the scanner in nvxrt/build. Work on a
    # private copy so no compiler output or Python state enters the reviewed tree.
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix='.radeon-fg-') as name:
        work = Path(name)
        tree = work / 'source'
        shutil.copytree(src, tree, ignore=shutil.ignore_patterns('build', '__pycache__', '*.pyc'))
        stage = work / 'install'
        layer = stage / 'nvxrt'
        layer.mkdir(parents=True)
        env = {'PATH': '/usr/bin:/bin', 'LC_ALL': 'C', 'HOME': str(work), 'TMPDIR': str(work)}

        def run(*cmd, **extra):
            subprocess.run(cmd, check=True, cwd=work, env=env | extra)

        so = stage / 'libnvidia-ngx-dlssg.so'
        shutil.copyfile(args.feature, so)
        verify(so, FEATURE)
        shutil.copyfile(args.license, stage / 'LICENSE.txt')
        for filename in ['LICENSE', 'NOTICE']:
            shutil.copyfile(tree / filename, layer / filename)
        run('g++', '-std=c++20', '-O2', '-shared', '-fPIC', '-pthread', '-Wl,-soname,libnvidia-ml.so.1',
            HERE / 'nvml.cpp', '-o', stage / 'libnvidia-ml.so.1')
        run('make', '-j2', '-C', tree / 'nvxrt')
        for filename in ['libVkLayer_nvxrt.so', 'nvxrt_layer.json']:
            shutil.copyfile(tree / 'nvxrt' / 'build' / filename, layer / filename)
        setup = tree / 'tools' / 'dlssg-setup'
        cache = stage / 'cache'
        if args.matrix:
            run('bash', setup, so, cache)
        if args.scalar_device:
            scalar = cache / 'scalar'
            run('bash', setup, so, scalar, PTXC_SCALAR_MMA='1', NVXRT_T1_DIR=str(work / 'no-t1'))
            if (scalar / 'setup-done.txt').read_text().strip() != FEATURE + ' beb50fb50b3b821b':
                raise SystemExit('Unexpected scalar translator version')
            for dev in args.scalar_device:
                (scalar / str(dev)).touch()
        stage.rename(dest)


def main():
    if not sys.flags.isolated:
        raise SystemExit('Use python3 -I')
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    p = commands.add_parser('prepare', help='verify and patch sources only, without executing upstream code')
    p.add_argument('archive', type=Path)
    p.add_argument('source', type=Path, help='new source directory for review')
    p.set_defaults(function=prepare)
    b = commands.add_parser('build-reviewed', help='compile and run the inspected local tools, after review only')
    b.add_argument('source', type=Path, help='trusted patched source directory from prepare')
    b.add_argument('feature', type=Path)
    b.add_argument('license', type=Path)
    b.add_argument('destination', type=Path, help='new private install directory')
    b.add_argument('--matrix', action='store_true')
    b.add_argument('--scalar-device', action='append', type=lambda text: int(text, 0), default=[])
    b.set_defaults(function=build)
    args = parser.parse_args()
    args.function(args)


if __name__ == '__main__':
    main()
