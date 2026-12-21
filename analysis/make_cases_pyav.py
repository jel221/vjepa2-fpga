#!/usr/bin/env python3
"""Regenerate the public V-JEPA 2 cases without the ffmpeg CLI, using PyAV for decoding.

  make_cases_pyav.py OUT_DIR [--cases small,large] [--hidden-seed S]

Identical to references/make_cases.py except that caseutil.video_frames (ffmpeg CLI,
rgb24 through the CLI's default bicubic swscale) is replaced by PyAV. Public cases are
accepted only if input.bin matches the input_sha256 recorded in case.json, so a
written public case is bit-identical to the official one. Golden outputs are then made
with the unchanged reference (references/run.py).
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__import__('os').environ.get('VJEPA2_ROOT', '.')).resolve()  # holds src/ and problems/
REF = ROOT / 'problems/vjepa2/environment/context/references'
sys.path[:0] = [str(REF), str(ROOT / 'src')]
import caseutil  # noqa: E402
import tensorfile  # noqa: E402


def pyav_frames(path, indices, interpolation):
    import av
    want, frames = set(indices), {}
    with av.open(str(path)) as box:
        stream = box.streams.video[0]
        stream.thread_type = 'NONE'
        for n, frame in enumerate(box.decode(stream)):
            if n in want:
                frames[n] = frame.to_ndarray(format='rgb24', interpolation=interpolation)
            if n >= max(indices):
                break
    if len(frames) != len(indices):
        raise ValueError(f'{path}: decoded {len(frames)} of {len(indices)} frames')
    return np.stack([frames[i] for i in indices])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out', type=Path)
    ap.add_argument('--cases', default='small,large')
    a = ap.parse_args()
    import make_cases
    for name in a.cases.split(','):
        expected = json.loads((REF / 'open' / name / 'case.json').read_text())['input_sha256']
        dataset, frames = make_cases.SPECS[name]
        case = a.out / name
        case.mkdir(parents=True, exist_ok=True)
        for interp in ('BICUBIC', 'BILINEAR', 'FAST_BILINEAR', 'POINT', 'LANCZOS'):
            make_cases.video_frames = lambda p, i, interp=interp: pyav_frames(p, i, interp)
            x, _ = make_cases.request(dataset, frames, 0, 101 if name == 'small' else 102)
            tensorfile.write(case / 'input', x)
            digest = caseutil.sha256(case / 'input.bin')
            print(f'{name}: interpolation {interp}: sha256 {"MATCH" if digest == expected else "differs"}', flush=True)
            if digest == expected:
                break
        else:
            sys.exit(f'{name}: no PyAV conversion reproduces the recorded input; not writing this case')
        shutil.copy(REF / 'open' / name / 'case.json', case / 'case.json')
        caseutil.link_weights(REF / 'weights', case)


if __name__ == '__main__':
    main()
