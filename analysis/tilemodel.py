#!/usr/bin/env python3
"""Sizing model for the unified-tile architecture (v11 exploration).

  tilemodel.py [--tiles 3] [--tm 2] [--mhz 200] [--pred8 attn|all|none] [--exp 64] [--eff 0.85]

T identical tiles (one per SLR). Each tile: a matrix unit of TM x 32 processing elements, each a
32-element block dot per cycle (16-bit BFP), or two packed 8-bit dots (p8: one operand shared
by two products), plus a vector unit (softmax exp at EXP scores/cycle, LayerNorm, GELU).
Work split: linear layers by output columns (each tile streams its own weight columns, reads
all A rows); attention by heads / query rows. QK^T and PV run on the same matrix unit, one after
the other per query tile; the softmax of tile u overlaps the matmuls of tile u + 1.
EFF: utilisation of the matrix unit (pipeline fill, A loads, tails).
"""
import argparse
import math


def mm_cycles(m, k, n, tm, pack):
    """C[m, n] = A[m, k] B[k, n] on one matrix unit: m / tm row groups x n / 32 column tiles x
    k / 32 blocks per cycle; pack = 2 for packed 8-bit."""
    return math.ceil(m / tm) * math.ceil(n / 32) * math.ceil(k / 32) / pack


def model(nc, nt, a):
    T, tm = a.tiles, a.tm
    pa = 2 if a.pred8 in ('attn', 'all') else 1     # predictor attention packing
    pg = 2 if a.pred8 == 'all' else 1                # predictor GEMM packing
    parts = dict(gemm=0.0, attn_mm=0.0, attn_sm=0.0, other=0.0)
    n = nc + nt

    def linear(rows, K, N, pack=1):
        parts['gemm'] += mm_cycles(rows, K, N, tm, pack) / T

    def attention(nkeys, nq, d, hd, pack=1):
        heads = d // hd
        mm = heads * (mm_cycles(nq, hd, nkeys, tm, pack) + mm_cycles(nq, nkeys, hd, tm, pack)) / T
        sm = heads * nq * nkeys / (a.exp * T)
        parts['attn_mm'] += mm
        parts['attn_sm'] += max(0.0, sm - mm)        # softmax beyond the overlapped matmuls

    linear(nc, 1536, 1024)
    for _ in range(24):
        linear(nc, 1024, 3072)
        attention(nc, nc, 1024, 64)
        linear(nc, 1024, 1024)
        linear(nc, 1024, 4096)
        linear(nc, 4096, 1024)
    linear(nc, 1024, 384)
    for l in range(12):
        nq = nt if l == 11 else n
        linear(n, 384, 1152, pg)
        attention(n, nq, 384, 32, pa)
        linear(nq, 384, 384, pg)
        linear(nq, 384, 1536, pg)
        linear(nq, 1536, 384, pg)
    linear(nt, 384, 1024, pg)
    tot = sum(parts.values()) / a.eff
    return tot, parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tiles', type=int, default=3)
    ap.add_argument('--tm', type=int, default=2)
    ap.add_argument('--mhz', type=float, default=200)
    ap.add_argument('--pred8', default='all', choices=['none', 'attn', 'all'])
    ap.add_argument('--exp', type=int, default=64, help='softmax exponentials per cycle per tile')
    ap.add_argument('--eff', type=float, default=0.85)
    a = ap.parse_args()
    lat = {}
    for name, nc, nt in (('small', 512, 1536), ('large', 2048, 6144)):
        tot, p = model(nc, nt, a)
        lat[name] = tot / (a.mhz * 1e6)
        s = sum(p.values())
        print(f"{name}: {lat[name]:.3f} s  " + "  ".join(f"{k} {v / s:5.1%}" for k, v in p.items()))
    print(f"geomean {math.sqrt(lat['small'] * lat['large']):.3f} s  "
          f"(tiles {a.tiles} x TM {a.tm} x 32 PEs = {a.tiles * a.tm * 1024} DSPs, {a.mhz:.0f} MHz)")


if __name__ == '__main__':
    main()
