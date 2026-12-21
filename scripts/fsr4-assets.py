"""Print sha256sum input for the native sidecar's reachable catalog payloads."""
import json
from pathlib import Path


def checksums(catalog):
    payloads, aliases = [], {}
    for row in catalog.splitlines():
        if row.startswith('{"'):
            record = json.loads('[' + row[1:-2] + ']')
            if len(record) == 2:
                aliases[record[0]] = record[1]
            else:
                payloads.append(record)
    selected = set()

    def add(key):
        i = aliases[key]
        while i >= 0 and i not in selected:
            selected.add(i)
            i = payloads[i][3]  # decoder.cpp reconstructs deltas recursively

    for model in ('fp8', 'int8'):
        add(f'{model}/auto-exposure.spv')
        for bank in ('standard', 'ultraperf'):
            add(f'{model}/models/4.1.1/weights_{bank}.bin')
        for tier in ('1080', '2160', '4320'):
            # The ABI accepts linear color only. No debug view, RCAS or Windows shaders.
            root = f'{model}/shaders/4.1.1/color-endpoints/{tier}'
            for exposure in ('auto', 'external'):
                families = ('',) if model == 'fp8' else ('standard/', 'ultraperf/')
                for family in families:
                    add(f'{root}/postpass/linear/{family}{exposure}.spv')
                for motion in ('display-mv', 'render-mv-inverted-depth', 'render-mv-normal-depth'):
                    for jitter in ('jitter', 'no-jitter'):
                        add(f'{root}/prepass/linear/{motion}/{exposure}/{jitter}.spv')
            if model == 'fp8':
                for layer in range(13):
                    if layer:
                        add(f'fp8/{tier}/pass{layer}.spv')
                    if layer != 6:  # no tensor padding for this layer
                        add(f'fp8/{tier}/pass{layer}_post.spv')
            else:
                for bank in ('native', 'ultraperf'):
                    for index in range(2, 26, 2):
                        shader = f'{tier}/{bank}/pass-{index:02}.spv'
                        exact = 'int8/optimized/exact/' + shader
                        add(exact if exact in aliases else 'int8/' + shader)
    return sorted((payloads[i][0], payloads[i][5]) for i in selected)


if __name__ == '__main__':
    catalog = Path(__file__).resolve().parents[1] / 'fsr4-sidecar/src/assets/catalog.inc'
    for path, digest in checksums(catalog.read_text()):
        print(f'{digest}  {path}')
