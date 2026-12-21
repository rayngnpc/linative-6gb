"""Emit FidelityFX_SC-compatible tables from the SDK's SR passes. No host C++ flags."""
import argparse
import concurrent.futures
import hashlib
import itertools
from pathlib import Path
import re
import struct
import subprocess

OPTIONS = ('REPROJECT_USE_LANCZOS_TYPE', 'HDR_COLOR_INPUT', 'LOW_RESOLUTION_MOTION_VECTORS',
           'JITTERED_MOTION_VECTORS', 'INVERTED_DEPTH', 'APPLY_SHARPENING')
PREFIX = 'FFX_FSR3UPSCALER_OPTION_'
GROUPS = ('constantBuffer', 'srvTexture', 'uavTexture', 'srvBuffer', 'uavBuffer', 'sampler', 'rtAccelerationStructure')
COUNTS = ('numConstantBuffers', 'numSRVTextures', 'numUAVTextures', 'numSRVBuffers', 'numUAVBuffers', 'numSamplers', 'numRTAccelerationStructures')


def reflect(data):
    """Only descriptor forms actually used by SR; reject new forms rather than guessing."""
    words = struct.unpack('<%dI' % (len(data)//4), data)
    assert words[0] == 0x07230203
    names, sets, slots, types, pointers, variables = {}, {}, {}, {}, {}, {}
    i = 5
    while i < len(words):
        n, op = divmod(words[i], 65536)
        assert n and i+n <= len(words)
        args = words[i+1:i+n]
        if op == 5:  # OpName
            names[args[0]] = struct.pack('<%dI' % (n-2), *args[1:]).split(b'\0')[0].decode()
        elif op == 71 and args[1] in (33, 34):  # Binding / DescriptorSet
            (slots if args[1] == 33 else sets)[args[0]] = args[2]
        elif op in (25, 26, 30):  # Image, Sampler, Struct
            types[args[0]] = (op, args[1:])
        elif op == 32:
            pointers[args[0]] = args[2]
        elif op == 59:
            variables[args[1]] = (args[0], args[2])
        i += n
    assert sets.keys() == slots.keys() and len(set(slots.values())) == len(slots)
    groups = [[] for _ in GROUPS]
    for var, slot in sorted(slots.items(), key=lambda p: p[1]):
        ptr, storage = variables[var]
        op, args = types[pointers[ptr]]
        if op == 30 and storage == 2:
            kind = 0
        elif op == 25 and args[1] == 1 and args[5] in (1, 2):  # 2D sampled / storage image
            kind = args[5]
        elif op == 26:
            kind = 5
        else:
            raise ValueError(f'unsupported descriptor: {names[var]}')
        assert sets[var] == 0 and re.fullmatch(r'\w+', names[var])
        groups[kind].append((names[var], slot))
    return groups


def table_record():
    fields = ['const uint8_t* blobData;', 'uint32_t blobSize;', 'const char* entryName;']
    fields += ['uint32_t ' + n + ';' for n in COUNTS]
    for g in GROUPS:
        fields += [f'const char** {g}Names;'] + [f'const uint32_t* {g}{field};' for field in ('Bindings','Counts','Spaces')]
    return '#pragma once\nstruct SrPermutation {\n' + '\n'.join(fields) + '\n};\n'


def compile_pass(shader, sdk, out, dxc):
    name = shader.stem
    p = out / name
    p.mkdir(exist_ok=True)
    header = ['#pragma once', '#include "sr_permutation.h"', 'union '+name+'_PermutationKey { uint32_t index; struct {']
    header += [f'uint32_t {PREFIX}{flag}:1;' for flag in OPTIONS] + ['}; };']
    sources, binaries, records, table = {}, {}, [], []
    for key in range(64):
        defs = [f'{PREFIX}{opt}={key>>bit & 1}' for bit,opt in enumerate(OPTIONS)]
        defs += ['FFX_GPU=1','FFX_HLSL=1','FFX_HLSL_SM=62','FFX_HALF=0','FFX_SPD_NO_WAVE_OPERATIONS=1','FFX_PREFER_WAVE64=',PREFIX+'UPSAMPLE_USE_LANCZOS_TYPE=2']
        pp = p / 'pass.hlsl'
        subprocess.run([dxc,'-P','-Fi',pp,'-T','cs_6_2','-HV','2018','-E','CS','-I',sdk/'upscalers/fsr3/include/gpu',
                        *['-D'+d for d in defs],shader],check=True)
        text = pp.read_text()
        assert 'namespace std' not in text
        # Untyped storage images allow FFX's narrowed intermediate and title output formats.
        # Vulkan requires the two images used with atomics to be explicitly R32ui.
        text = re.sub(r'^(\s*(?:globallycoherent\s+)?RWTexture2D<FfxUInt32>\s+rw_(?:spd_global_atomic|reconstructed_previous_nearest_depth)\b)',
                      r'[[vk::image_format("r32ui")]] \1',text,flags=re.M)
        # These three private resources are also read via storage image descriptors.
        for resource, fmt in [('rw_new_locks','r8'), ('rw_frame_info','rgba32f'), ('rw_spd_mip5','rg16f')]:
            text = re.sub(r'^(\s*(?:globallycoherent\s+)?RWTexture2D<[^>]+>\s+' + resource + r'\b)',
                          f'[[vk::image_format("{fmt}")]] ' + r'\1', text, flags=re.M)
        text = re.sub(r'^#line .*$', '', text, flags=re.M)
        digest = hashlib.sha256(text.encode()).digest()
        if digest not in sources:
            pp.write_text(text)
            binary = p/'pass.spv'
            subprocess.run([dxc,'-spirv','-T','cs_6_2','-E','CS','-HV','2018','-fspv-target-env=vulkan1.1',
                            '-fspv-use-unknown-image-format','-fvk-use-dx-layout','-fvk-u-shift','64','0',
                            '-fvk-b-shift','128','0','-fvk-s-shift','320','0',pp,'-Fo',binary],check=True)
            data = binary.read_bytes()
            if data not in binaries:
                idx = binaries[data] = len(records)
                base = f'{name}_{idx}'
                words = struct.unpack('<%dI' % (len(data)//4),data)
                header.append(f'static const uint32_t {base}[] = {{'+','.join(map(hex,words))+'};')
                groups = reflect(data)
                record = [f'reinterpret_cast<const uint8_t*>({base})',f'sizeof({base})','"CS"',*[str(len(g)) for g in groups]]
                for g,bindings in zip(GROUPS,groups):
                    for field,values,ty in [('names',[f'"{s}"' for s,_ in bindings],'const char*'),
                                            ('slots',[str(i) for _,i in bindings],'const uint32_t'),
                                            ('counts',['1']*len(bindings),'const uint32_t'),('spaces',['0']*len(bindings),'const uint32_t')]:
                        sym = f'{base}_{g}_{field}'
                        if values:
                            header.append(f'static {ty} {sym}[] = {{'+','.join(values)+'};')
                        record.append(sym if values else 'nullptr')
                records.append('{'+','.join(record)+'}')
            sources[digest] = binaries[data]
        table.append(str(sources[digest]))
    prefix = 'g_'+name
    header += [f'static const int32_t {prefix}_IndirectionTable[] = {{'+','.join(table)+'};',
               f'static const SrPermutation {prefix}_PermutationInfo[] = {{'+',\n'.join(records)+'};']
    (out/(name+'_permutations.h')).write_text('\n'.join(header)+'\n')
    # The provider exposes only portable FP32/default subgroup. Don't silently run FP32
    # if someone later enables the other capabilities: return an empty blob for those.
    for ext in ('_wave64','_16bit','_wave64_16bit'):
        prefix = 'g_'+name+ext
        (out/(name+ext+'_permutations.h')).write_text(f'static const int32_t {prefix}_IndirectionTable[64] = {{}};\nstatic const SrPermutation {prefix}_PermutationInfo[1] = {{}};\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('sdk',type=Path); cli.add_argument('out',type=Path); cli.add_argument('dxc'); cli.add_argument('--jobs',type=int,default=1)
    a = cli.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'sr_permutation.h').write_text(table_record())
    shaders = sorted((a.sdk/'upscalers/fsr3/internal/shaders').glob('ffx_fsr3upscaler_*_pass.hlsl'))
    assert len(shaders) == 10
    with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:
        list(pool.map(compile_pass,shaders,itertools.repeat(a.sdk),itertools.repeat(a.out),itertools.repeat(a.dxc)))
