#!/usr/bin/env python3
"""Precision study: emulate candidate FPGA number formats on the reference model.

  precision.py CASE [--configs a,b,...] [--threads N] [--out results.json]

Runs the FP32 reference once, then each config, and reports the problem's metric
(rel_l2 over the full padded output tensors) for context_features and predictions.

Formats (applied to the two operands of every matrix product, along the reduction axis):
  fp32            no rounding
  bf16 / fp16     IEEE-style rounding of each element
  bfpM_B          block floating point: one shared power-of-two exponent per B
                  consecutive elements along the reduction axis, M-bit signed mantissas
                  (the format a DSP-based integer dot-product engine consumes)
Accumulation, residual stream, LayerNorm, softmax normalisation and GELU stay FP32
unless a config says otherwise.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__import__('os').environ.get('VJEPA2_ROOT', '.')).resolve()  # holds src/ and problems/
REF = ROOT / 'problems/vjepa2/environment/context/references'
sys.path[:0] = [str(REF), str(ROOT / 'src')]
import run as ref  # noqa: E402
from model import VJEPA2, rope_3d  # noqa: E402


def bfp(x, mbits, block):
    """Block floating point along the last axis (shared exponent per `block` elements)."""
    shape, k = x.shape, x.shape[-1]
    pad = (-k) % block
    if pad:
        x = F.pad(x, (0, pad))
    xr = x.reshape(*x.shape[:-1], -1, block)
    amax = xr.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    scale = torch.exp2(torch.floor(torch.log2(amax)) - (mbits - 2))
    lim = 2 ** (mbits - 1) - 1
    q = torch.round(xr / scale).clamp(-lim, lim) * scale
    q = q.reshape(*x.shape)
    return q[..., :k] if pad else q


def quant(x, fmt):
    """Round x [..., K] to format `fmt`, blocks along the last (reduction) axis."""
    if fmt == 'fp32':
        return x
    if fmt == 'bf16':
        return x.to(torch.bfloat16).float()
    if fmt == 'fp16':
        return x.to(torch.float16).float()
    if fmt.startswith('bfp'):
        m, b = fmt[3:].split('_')
        return bfp(x, int(m), int(b))
    raise ValueError(fmt)


# Each config: formats for linear layers (gemm), attention scores (qk), the
# probability x value product (pv), the stored probabilities (prob), the exp
# argument fraction bits of a LUT-based exp2 (exp_frac, None = exact exp), and
# the storage format of activations that round-trip through HBM (store).
CONFIGS = {
    'fp32':        dict(gemm='fp32', qk='fp32', pv='fp32', prob='fp32', exp_frac=None, store='fp32'),
    'bf16':        dict(gemm='bf16', qk='bf16', pv='bf16', prob='bf16', exp_frac=None, store='fp32'),
    'fp16':        dict(gemm='fp16', qk='fp16', pv='fp16', prob='fp16', exp_frac=None, store='fp32'),
    'bf16_store':  dict(gemm='bf16', qk='bf16', pv='bf16', prob='bf16', exp_frac=None, store='bf16'),
    'bfp16_32':    dict(gemm='bfp16_32', qk='bfp16_32', pv='bfp16_32', prob='bfp16_32', exp_frac=None, store='fp32'),
    'bfp12_32':    dict(gemm='bfp12_32', qk='bfp12_32', pv='bfp12_32', prob='bfp12_32', exp_frac=None, store='fp32'),
    'bfp8_16':     dict(gemm='bfp8_16', qk='bfp8_16', pv='bfp8_16', prob='bfp8_16', exp_frac=None, store='fp32'),
    'bfp8_32':     dict(gemm='bfp8_32', qk='bfp8_32', pv='bfp8_32', prob='bfp8_32', exp_frac=None, store='fp32'),
    'bfp8g_bf16a': dict(gemm='bfp8_16', qk='bf16', pv='bf16', prob='bf16', exp_frac=None, store='fp32'),
    'bfp8_16_lut': dict(gemm='bfp8_16', qk='bfp8_16', pv='bfp8_16', prob='bfp8_16', exp_frac=6, store='bf16'),
    'bfp8_32_lut': dict(gemm='bfp8_32', qk='bfp8_32', pv='bfp8_32', prob='bfp8_32', exp_frac=6, store='bf16'),
}
FP32 = CONFIGS['fp32']
# Ablation: one encoder op class at 8-bit block FP, everything else FP32.
for _op in ('patch', 'qkv', 'proj', 'fc1', 'fc2', 'qk'):
    CONFIGS[f'abl_enc_{_op}'] = {**FP32, f'enc.{_op}': 'bfp8_16'}
CONFIGS['abl_enc_pv'] = {**FP32, 'enc.pv': 'bfp8_16', 'enc.prob': 'bfp8_16'}
CONFIGS['abl_pred8'] = {**FP32, 'pred.gemm': 'bfp8_16', 'pred.qk': 'bfp8_16', 'pred.pv': 'bfp8_16',
                        'pred.prob': 'bfp8_16'}
# Mixed candidates: 12-bit encoder, 8-bit predictor (the predictor is half the large-case work).
_B8 = dict(gemm='bfp8_16', qk='bfp8_16', pv='bfp8_16', prob='bfp8_16')
CONFIGS['mix_e12_p8'] = {**FP32, **{f'enc.{k}': 'bfp12_32' for k in _B8}, **{f'pred.{k}': v for k, v in _B8.items()}}
CONFIGS['abl_store_bf16'] = {**FP32, 'store': 'bf16'}
CONFIGS['abl_lut6'] = {**FP32, 'exp_frac': 6}
CONFIGS['mix_e12_p8_lut'] = {**CONFIGS['mix_e12_p8'], 'exp_frac': 6, 'store': 'bf16'}

# Final candidates. DSP48E2 multiplies 27x18 bits at the cost of 12x12, so a 16-bit mantissa
# costs the same DSPs as 12-bit; only 8-bit halves the DSP cost (two products per DSP).
_E16 = {f'enc.{k}': 'bfp16_32' for k in ('gemm', 'qk', 'pv', 'prob')}
_P16 = {f'pred.{k}': 'bfp16_32' for k in ('gemm', 'qk', 'pv', 'prob')}
_P8 = {f'pred.{k}': 'bfp8_16' for k in ('gemm', 'qk', 'pv', 'prob')}
_E12 = {f'enc.{k}': 'bfp12_32' for k in ('gemm', 'qk', 'pv', 'prob')}
CONFIGS['final_a'] = {**FP32, **_E16, **_P16, 'exp_frac': 6, 'store': 'fp16'}
CONFIGS['final_b'] = {**FP32, **_E16, **_P8, 'exp_frac': 6, 'store': 'fp16'}
CONFIGS['final_c'] = {**FP32, **_E12, **_P8, 'exp_frac': 6, 'store': 'fp16'}
CONFIGS['final_b_bf16store'] = {**FP32, **_E16, **_P8, 'exp_frac': 6, 'store': 'bf16'}


class QModel(VJEPA2):
    """VJEPA2 with emulated formats. Weights are rounded once and cached."""

    def __init__(self, weights, q):
        super().__init__(weights)
        self.q = q
        self.wq = {}

    def fmt(self, name, kind='gemm'):
        """Format for a tensor of layer `name`: the most specific of
        '<stack>.<op>', '<op>', '<stack>.<kind>', '<kind>' present in the config.
        stack: enc | pred; op: patch qkv proj fc1 fc2 emb out (gemm) or qk pv prob (attention)."""
        stack = 'enc' if name.startswith('encoder') else 'pred'
        if kind != 'gemm':
            op = kind
        elif 'patch' in name:
            op = 'patch'
        elif any(p in name for p in ('query', 'key', 'value')):
            op = 'qkv'
        elif 'attention.proj' in name:
            op = 'proj'
        elif 'fc1' in name or 'fc2' in name:
            op = 'fc1' if 'fc1' in name else 'fc2'
        else:
            op = 'emb' if 'embeddings' in name else 'out'
        for key in (f'{stack}.{op}', op, f'{stack}.{kind}', kind):
            if key in self.q:
                return self.q[key]
        raise KeyError(kind)

    def weight(self, name):
        if name not in self.wq:
            w = self.w[name]
            self.wq[name] = quant(w.flatten(1), self.fmt(name)).reshape(w.shape)
        return self.wq[name]

    def store(self, x):
        return quant(x, self.q['store']) if self.q['store'] != 'fp32' else x

    def linear(self, x, name):
        return F.linear(quant(x, self.fmt(name)), self.weight(name + '.weight'), self.w[name + '.bias'])

    def softmax_pv(self, s, v, name):
        s = s - s.amax(-1, keepdim=True)
        if self.q['exp_frac'] is None:
            p = torch.exp(s)
        else:   # exp2 with a 2^f-entry table on the fraction: quantises the argument
            t = s * math.log2(math.e)
            f = 2 ** self.q['exp_frac']
            p = torch.exp2(torch.round(t * f) / f)
        denom = p.sum(-1, keepdim=True)        # FP32 sum of the unrounded terms
        p = quant(p, self.fmt(name, 'prob'))   # rounded along the key axis
        vq = quant(v.T.contiguous(), self.fmt(name, 'pv')).T   # V blocked along the key axis
        return (p @ vq) / denom

    def attention(self, x, index, name, heads):
        n, d = x.shape
        q, k, v = [self.store(self.linear(x, f'{name}.attention.{p}')).reshape(n, heads, d // heads).transpose(0, 1)
                   for p in ('query', 'key', 'value')]
        q, k = rope_3d(q, index, self.c), rope_3d(k, index, self.c)
        q, k = quant(q, self.fmt(name, 'qk')), quant(k, self.fmt(name, 'qk'))
        out = torch.empty_like(q)
        for i in range(heads):
            out[i] = self.softmax_pv((q[i] @ k[i].T) * (d // heads) ** -0.5, v[i], name)
        return self.linear(self.store(out.transpose(0, 1).reshape(n, d)), f'{name}.attention.proj')

    def block(self, x, index, name, heads):
        x = x + self.attention(self.norm(x, f'{name}.norm1'), index, name, heads)
        h = self.linear(self.norm(x, f'{name}.norm2'), f'{name}.mlp.fc1')
        return x + self.linear(self.store(F.gelu(h)), f'{name}.mlp.fc2')

    def encode(self, video, context):
        name = 'encoder.embeddings.patch_embeddings.proj'
        p = quant(self.patches(video.to(self.dtype), context), self.fmt(name))
        x = p @ self.weight(name + '.weight').flatten(1).T + self.w[name + '.bias']
        for i in range(self.c['encoder_layers']):
            x = self.block(x, context, f'encoder.layer.{i}', self.c['encoder_heads'])
        return self.norm(x, 'encoder.layernorm')


def rel_l2(y, g):
    return float(np.linalg.norm((y - g).ravel()) / np.linalg.norm(g.ravel()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('case', type=Path)
    ap.add_argument('--configs', default=','.join(CONFIGS))
    ap.add_argument('--threads', type=int, default=32)
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    weights = ref.load_weights(a.case / 'weights.bin')
    req = ref.load_input(a.case)
    t0 = time.perf_counter()
    gold = ref.run(VJEPA2(weights), req)
    print(f'fp32 reference: {time.perf_counter() - t0:.1f}s', flush=True)
    results = {}
    for name in a.configs.split(','):
        t0 = time.perf_counter()
        out = ref.run(QModel(weights, CONFIGS[name]), req)
        r = {k: rel_l2(out[k], gold[k]) for k in gold}
        r['finite'] = bool(all(np.isfinite(v).all() for v in out.values()))
        r['seconds'] = round(time.perf_counter() - t0, 1)
        results[name] = r
        print(f'{name:14s} features {r["context_features"]:.5f}  predictions {r["predictions"]:.5f}'
              f'  finite={r["finite"]}  ({r["seconds"]}s)', flush=True)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({'case': str(a.case), 'configs': CONFIGS, 'results': results}, indent=1))


if __name__ == '__main__':
    main()
