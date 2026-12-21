"""Compile AMD SDK 2.4 frame interpolation and optical flow for native Vulkan.

Adapted from the host SR shader table generator. Only FP32/default subgroup
variants are supplied. Generated shader data lives in the build tree.
"""
import argparse
import concurrent.futures
import hashlib
import itertools
from pathlib import Path
import re
import struct
import subprocess

GROUPS = ('constantBuffer', 'srvTexture', 'uavTexture', 'srvBuffer', 'uavBuffer', 'sampler', 'rtAccelerationStructure')
COUNTS = ('numConstantBuffers', 'numSRVTextures', 'numUAVTextures', 'numSRVBuffers', 'numUAVBuffers', 'numSamplers', 'numRTAccelerationStructures')


def reflect(data):
    """Only descriptor forms actually used by frame generation; reject new forms rather than guessing."""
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
        if op == 30 and names[var] in ('r_counters', 'rw_counters') and storage in (2, 12):
            kind = 3 if names[var] == 'r_counters' else 4
        elif op == 30 and storage == 2:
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
    return '#pragma once\nstruct FgPermutation {\n' + '\n'.join(fields) + '\n};\n'


def compile_pass(shader, sdk, out, dxc):
    name = shader.stem
    flow = name.startswith('ffx_opticalflow_')
    prefix = 'FFX_OPTICALFLOW_OPTION_' if flow else 'FFX_FRAMEINTERPOLATION_OPTION_'
    flags = ('HDR_COLOR_INPUT',) if flow else ('LOW_RES_MOTION_VECTORS', 'JITTER_MOTION_VECTORS', 'INVERTED_DEPTH')
    options = [prefix + flag for flag in flags]
    p = out / name
    p.mkdir(exist_ok=True)
    header = ['#pragma once', '#include "fg_permutation.h"', 'union '+name+'_PermutationKey { uint32_t index; struct {']
    header += [f'uint32_t {flag}:1;' for flag in options] + ['}; };']
    sources, binaries, records, table = {}, {}, ['{}'], []
    for key in range(1 << len(options)):
        defs = [f'{opt}={key>>bit & 1}' for bit,opt in enumerate(options)]
        defs += ['FFX_GPU=1','FFX_HLSL=1','FFX_HLSL_SM=62','FFX_HALF=0','FFX_SPD_NO_WAVE_OPERATIONS=1','FFX_PREFER_WAVE64=']
        # SDK 2.4 has no MotionVectorJitterCancellation() in FI. Refuse
        # jittered vectors instead of compiling a non-jittered replacement.
        if not flow and key & 2:
            table.append('0')
            continue
        pp = p / 'pass.hlsl'
        subprocess.run([dxc,'-P','-Fi',pp,'-T','cs_6_2','-HV','2018','-E','CS','-I',sdk/'framegeneration/fsr3/include/gpu',
                        *['-D'+d for d in defs],shader],check=True)
        text = pp.read_text()
        assert 'namespace std' not in text
        # FI stores its interpolation mask separately. Vulkan still requires
        # four components on writes to the RGBA output view (VUID 08795).
        if 'RWTexture2D<FfxFloat32x3> rw_output' in text:
            text = text.replace('RWTexture2D<FfxFloat32x3> rw_output', 'RWTexture2D<FfxFloat32x4> rw_output')
            text = text.replace('FfxFloat32x4(rw_output[iPxPos], rw_inpainting_mask',
                                'FfxFloat32x4(rw_output[iPxPos].rgb, rw_inpainting_mask')
            text = text.replace('rw_output[iPxPos] = val.rgb;', 'rw_output[iPxPos] = FfxFloat32x4(val.rgb, 1.0);')
        # Atomics require explicit formats. Other typed reads target private SDK
        # resources, whose formats come from the SDK's resource descriptions.
        def typed(m):
            name = m[2]
            if name.startswith('rw_optical_flow_input'):
                fmt = 'r8ui'
            elif name in ('rw_optical_flow', 'rw_optical_flow_next_level'):
                fmt = 'rg16i'
            elif name == 'rw_optical_flow_scd_previous_histogram':
                fmt = 'r32f'
            elif re.fullmatch(r'rw_(?:optical_flow_(?:scd_\w+|histogram|global_motion_search)|reconstructed_depth_\w+|(?:game|optical_flow)_motion_vector_field_[xy])', name):
                fmt = 'r32ui'
            elif name.startswith('rw_inpainting_pyramid'):
                fmt = 'rgba16f'
            elif name == 'rw_inpainting_mask':
                fmt = 'r8'
            elif name == 'rw_disocclusion_mask':
                fmt = 'rg8'
            else:
                return m[0]
            return f'[[vk::image_format("{fmt}")]] ' + m[0]
        text = re.sub(r'^([ \t]*(?:globallycoherent\s+)?RWTexture2D<[^>]+>\s+)(rw_\w+)\b', typed, text, flags=re.M)
        text = re.sub(r'^#line .*$', '', text, flags=re.M)
        digest = hashlib.sha256(text.encode()).digest()
        if digest not in sources:
            pp.write_text(text)
            binary = p/'pass.spv'
            subprocess.run([dxc,'-spirv','-T','cs_6_2','-E','CS','-HV','2018','-fspv-target-env=vulkan1.1',
                            '-fspv-use-unknown-image-format','-fvk-use-dx-layout','-fvk-u-shift','64','0',
                            '-fvk-b-shift','128','0','-fvk-s-shift','320','0',pp,'-Fo',binary],check=True)
            subprocess.run(['spirv-val', '--target-env', 'vulkan1.3', binary], check=True)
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
               f'static const FgPermutation {prefix}_PermutationInfo[] = {{'+',\n'.join(records)+'};']
    (out/(name+'_permutations.h')).write_text('\n'.join(header)+'\n')
    print(name, 'supported', len(table) - table.count('0'), 'unique', len(records) - 1, flush=True)
    # The provider exposes only portable FP32/default subgroup. Don't silently run FP32
    # if someone later enables the other capabilities: return an empty blob for those.
    for ext in ('_wave64','_16bit','_wave64_16bit'):
        prefix = 'g_'+name+ext
        (out/(name+ext+'_permutations.h')).write_text(f'static const int32_t {prefix}_IndirectionTable[64] = {{}};\nstatic const FgPermutation {prefix}_PermutationInfo[1] = {{}};\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('sdk',type=Path); cli.add_argument('out',type=Path); cli.add_argument('dxc'); cli.add_argument('--jobs',type=int,default=1)
    a = cli.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'fg_permutation.h').write_text(table_record())
    shaders = sorted((a.sdk/'framegeneration/fsr3/internal/shaders').glob('ffx_*.hlsl'))
    assert len(shaders) == 18
    with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:
        list(pool.map(compile_pass,shaders,itertools.repeat(a.sdk),itertools.repeat(a.out),itertools.repeat(a.dxc)))
