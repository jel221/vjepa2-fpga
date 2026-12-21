#!/usr/bin/env python3
"""Can the encoder GEMMs run in packed 8-bit (bfp8, blocks of 16) if a few 32-wide K blocks
that hold outlier channels stay at 16 bits?

  outlier_study.py CASE [--configs a,b,...] [--calib CALIB.json] [--write-calib OUT.json]

Formats (encoder GEMMs only; encoder attention bfp16_32, predictor bfp8_16 attention and
bfp16_32 GEMMs, i.e. the implemented v5 kernel, unless a config says otherwise):
  a / w        separate activation / weight formats ('bfp8_16', 'bfp16_32', ...)
  wide_dyn N   per activation row, the N 32-blocks with the largest amax at bfp16_32 (upper
               bound: not implementable when the weight side must match per row)
  wide_static  per GEMM input, a fixed set of 32-blocks at bfp16_32 for A and W, chosen by
               calibration: blocks whose amax over rows exceeds `ratio` x the median block amax
Reference: the FP32 model (relative L2 as in the checker).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import precision as P  # noqa: E402

BASE = {**P.FP32, 'enc.gemm': 'bfp16_32', 'enc.qk': 'bfp16_32', 'enc.pv': 'bfp16_32', 'enc.prob': 'bfp16_32',
        'pred.gemm': 'bfp16_32', 'pred.qk': 'bfp8_16', 'pred.pv': 'bfp8_16', 'pred.prob': 'bfp8_16',
        'exp_frac': 6, 'store': 'fp16'}
ENC_OPS = ('patch', 'qkv', 'proj', 'fc1', 'fc2')

CONFIGS = {
    'v5': {},
    'w8a16': {'a': 'bfp16_32', 'w': 'bfp8_16'},
    'w16a8': {'a': 'bfp8_16', 'w': 'bfp16_32'},
    'w8a8': {'a': 'bfp8_16', 'w': 'bfp8_16'},
    'w8a8_dyn1': {'a': 'bfp8_16', 'w': 'bfp8_16', 'wide_dyn': 1},
    'w8a8_dyn2': {'a': 'bfp8_16', 'w': 'bfp8_16', 'wide_dyn': 2},
    'w8a8_dyn4': {'a': 'bfp8_16', 'w': 'bfp8_16', 'wide_dyn': 4},
    'w8a8_s8': {'a': 'bfp8_16', 'w': 'bfp8_16', 'wide_static': 8.0},
    'w8a8_s4': {'a': 'bfp8_16', 'w': 'bfp8_16', 'wide_static': 4.0},
    'w8a8_s3': {'a': 'bfp8_16', 'w': 'bfp8_16', 'wide_static': 3.0},
    'w8a8_nopatch_s4': {'a': 'bfp8_16', 'w': 'bfp8_16', 'wide_static': 4.0, 'skip': ('patch',)},
}
# which encoder GEMMs must stay 16-bit (patch always 16-bit here)
for _keep in ((), ('fc2',), ('qkv',), ('fc1',), ('proj',), ('fc2', 'proj'), ('qkv', 'proj')):
    _n = 'p16' + ''.join('_' + k for k in _keep)
    CONFIGS[_n] = {'a': 'bfp8_16', 'w': 'bfp8_16', 'skip': ('patch',) + _keep}
    CONFIGS[_n + '_a8b8'] = {'a': 'bfp8_8', 'w': 'bfp8_16', 'skip': ('patch',) + _keep}
CONFIGS['p16_w8a16'] = {'a': 'bfp16_32', 'w': 'bfp8_16', 'skip': ('patch',)}


def op_of(name):
    if 'patch' in name:
        return 'patch'
    if any(p in name for p in ('query', 'key', 'value')):
        return 'qkv'
    if 'attention.proj' in name:
        return 'proj'
    return 'fc1' if 'fc1' in name else 'fc2'


def blocks32(x):
    k = x.shape[-1]
    return x.reshape(*x.shape[:-1], k // 32, 32)


class OModel(P.QModel):
    def __init__(self, weights, cfg, calib=None, record=None):
        super().__init__(weights, BASE)
        self.cfg = cfg
        self.calib = calib or {}
        self.record = record        # name -> per-32-block amax over rows (calibration pass)

    def enc_q(self, name):
        return name.startswith('encoder') and op_of(name) not in self.cfg.get('skip', ()) and 'a' in self.cfg

    def mixed(self, x, wide):
        """x [..., K]: bfp8_16 except 32-blocks where `wide` (broadcastable to [..., K/32]) is set."""
        q8 = P.quant(x, self.cfg['a'] if x is not None else 'bfp8_16')
        q16 = P.quant(x, 'bfp16_32')
        m = wide.unsqueeze(-1).expand(*blocks32(x).shape).reshape(x.shape)
        return torch.where(m, q16, q8)

    def linear(self, x, name):
        if self.record is not None and name.startswith('encoder'):
            amax = blocks32(x.abs()).amax(-1).amax(0)
            prev = self.record.get(name)
            self.record[name] = amax if prev is None else torch.maximum(prev, amax)
        if not self.enc_q(name):
            return super().linear(x, name)
        w = self.w[name + '.weight']
        K = x.shape[-1]
        if 'wide_dyn' in self.cfg:
            n = self.cfg['wide_dyn']
            am = blocks32(x.abs()).amax(-1)
            top = am.topk(n, -1).indices
            wide = torch.zeros_like(am, dtype=torch.bool).scatter_(-1, top, True)
            xa = torch.where(wide.unsqueeze(-1).expand(*blocks32(x).shape).reshape(x.shape),
                             P.quant(x, 'bfp16_32'), P.quant(x, self.cfg['a']))
            # weight side: each row picks its own blocks; emulate exactly by splitting the sum
            wq8, wq16 = P.quant(w, self.cfg['w']), P.quant(w, 'bfp16_32')
            m = wide.unsqueeze(-1).expand(*blocks32(x).shape).reshape(x.shape).float()
            y = (xa * (1 - m)) @ wq8.T + (xa * m) @ wq16.T
            return y + self.w[name + '.bias']
        if 'wide_static' in self.cfg:
            wide = self.calib[name]
            xa = self.mixed(x, wide)
            wk = '_wq_' + name
            if wk not in self.wq:
                self.wq[wk] = self.mixed(w, wide)
            return F.linear(xa, self.wq[wk], self.w[name + '.bias'])
        wk = '_w_' + self.cfg['w'] + name
        if wk not in self.wq:
            self.wq[wk] = P.quant(w, self.cfg['w'])
        return F.linear(P.quant(x, self.cfg['a']), self.wq[wk], self.w[name + '.bias'])

    def encode(self, video, context):
        name = 'encoder.embeddings.patch_embeddings.proj'
        p = self.patches(video.to(self.dtype), context)
        w = self.w[name + '.weight'].flatten(1)
        x = self.linear_raw(p, w, name)
        for i in range(self.c['encoder_layers']):
            x = self.block(x, context, f'encoder.layer.{i}', self.c['encoder_heads'])
        return self.norm(x, 'encoder.layernorm')

    def linear_raw(self, p, w, name):
        saved = self.w.get(name + '.weight')
        self.w[name + '.weight'] = w
        y = self.linear(p, name)
        self.w[name + '.weight'] = saved
        return y


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('case', type=Path)
    ap.add_argument('--configs', default=','.join(CONFIGS))
    ap.add_argument('--calib', type=Path)
    ap.add_argument('--write-calib', type=Path)
    ap.add_argument('--threads', type=int, default=32)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    weights = P.ref.load_weights(a.case / 'weights.bin')
    req = P.ref.load_input(a.case)
    gold = P.ref.run(P.VJEPA2(weights), req)
    rec = None
    if a.write_calib:
        rec = {}
        P.ref.run(OModel(weights, {}, record=rec), req)
        a.write_calib.write_text(json.dumps({k: v.tolist() for k, v in rec.items()}))
        print(f'wrote block amax of {len(rec)} GEMM inputs to {a.write_calib}')
    amax = json.loads(a.calib.read_text()) if a.calib else ({k: v.tolist() for k, v in rec.items()} if rec else {})
    for name in a.configs.split(','):
        cfg = CONFIGS[name]
        calib = {}
        if 'wide_static' in cfg:
            for k, v in amax.items():
                v = torch.tensor(v)
                calib[k] = v > cfg['wide_static'] * v.median()
            nw = sum(int(m.sum()) for m in calib.values())
            nt = sum(m.numel() for m in calib.values())
        t0 = time.perf_counter()
        out = P.ref.run(OModel(weights, cfg, calib), req)
        r = {k: P.rel_l2(out[k], gold[k]) for k in gold}
        extra = f'  wide blocks {nw}/{nt} ({100 * nw / nt:.1f}%)' if 'wide_static' in cfg else ''
        print(f'{name:18s} features {r["context_features"]:.5f}  predictions {r["predictions"]:.5f}'
              f'  ({time.perf_counter() - t0:.0f}s){extra}', flush=True)


if __name__ == '__main__':
    main()
