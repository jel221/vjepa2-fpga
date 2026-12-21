#!/usr/bin/env python3
"""Default weight layout: copy the standard weights unchanged to HBM address 0.

Edit this script to transpose, tile or distribute weights; see src/weight_layout.md.
Usage: python3 prepare_weights.py WEIGHTS_DIR OUTPUT_DIR
"""
import hashlib
import json
from pathlib import Path
import shutil
import sys


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    weights, output = map(Path, sys.argv[1:])
    size = json.loads((weights / 'weights.json').read_text())['bytes']
    if (weights / 'weights.bin').stat().st_size != size:
        raise ValueError('weights.bin size differs from weights.json')
    output.mkdir(parents=True, exist_ok=True)
    target = output / 'weights.bin'
    shutil.copyfile(weights / 'weights.bin', target)
    digest = hashlib.sha256()
    with target.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 24), b''):
            digest.update(chunk)
    segments = [{'address': 0, 'size': size, 'file': target.name, 'sha256': digest.hexdigest()}]
    (output / 'layout.json').write_text(json.dumps(segments, indent=2) + '\n')


if __name__ == '__main__':
    main()
