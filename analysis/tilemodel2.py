#!/usr/bin/env python3
"""Cycle model of the three-tile kernel as implemented in vjepa2t.cpp / tile.h (v11).

  tilemodel2.py [--rows 2,2,2] [--mhz 200] [--ln-passes 3] [--a-overlap] [--pred8-gemm]

Tile k has a TTM_k x 32 matrix unit (--rows); every tile gets the same share of a GEMM's
column tiles (split3 in vjepa2t.cpp: equal counts, so the slowest tile sets the time) unless
--proportional, which splits columns / heads / LN rows in proportion to TTM_k.
GEMM per tile and super-tile: A load (rows x KB cycles, not overlapped with compute unless
--a-overlap), then NT_k column tiles of KB x ceil(rows / TTM) cycles (16-bit; packed 8-bit
predictor GEMMs halve this with --pred8-gemm).
Attention per tile and head: K / V load 3 n HB cycles, per query block of 64 rows: Q load
64 HB, (nsb + 2) steps of max(64, MU cycles), output 64 HB (16-bit) or 96 (p8).
LayerNorm: --ln-passes passes over the tile's rows at one FP32 beat (16 values) per cycle.
"""
import argparse
import math


def split(n, w):
    """integer split of n items by weights w (largest remainders)."""
    tot = sum(w)
    base = [n * x // tot for x in w]
    rem = n - sum(base)
    order = sorted(range(len(w)), key=lambda k: -(n * w[k] / tot - base[k]))
    for k in order[:rem]:
        base[k] += 1
    return base


def model(nc, nt, a):
    T = a.rows
    W = T if a.proportional else [1] * len(T)
    t = dict(gemm=0.0, aload=0.0, attn=0.0, ln=0.0)

    GW = [w if g else 0 for w, g in zip(W, a.gemm_tiles)]

    def gemm(rows, K, N, pred=False, seg3=False):
        KB = K // 32
        NTs = split(N // 32, GW)
        ms = min(65536 // KB, 2048)
        nsup = math.ceil(rows / ms)
        worst_c, worst_a = 0.0, 0.0
        tot = []
        for k in range(3):
            c = a_ = 0.0
            for s in range(nsup):
                r = min(ms, rows - s * ms)
                mg = max(16, math.ceil(r / T[k]))
                cyc = KB * mg / (2 if (pred and a.pred8_gemm) else 1)
                c += NTs[k] * cyc
                a_ += 0 if a.a_overlap else r * KB
            tot.append((c + a_, c, a_))
        k = max(range(3), key=lambda i: tot[i][0])
        t['gemm'] += tot[k][1]
        t['aload'] += tot[k][2]

    def attn(n, nq, d, hd, p8):
        H = d // hd
        AW = [w if at else 0 for w, at in zip(W, a.attn_tiles)]
        Hs = split(H, AW)
        HB = hd // 32
        nsb = n // (64 if p8 else 32)
        nqb = math.ceil(nq / 64)
        worst = 0.0
        for k in range(3):
            mu = (HB * 64 / T[k]) * 2 if not p8 else (64 / T[k]) * 2   # QK + PV cycles per step
            step = max(64, mu)
            per_head = 3 * n * HB + nqb * (64 * HB + (nsb + 2) * step + (96 if p8 else 64 * HB))
            worst = max(worst, Hs[k] * per_head)
        t['attn'] += worst

    def ln(rows, d):
        Rs = split(rows, GW)
        t['ln'] += max(Rs) * d / 16 * a.ln_passes

    gemm(nc, 1536, 1024)
    for _ in range(24):
        ln(nc, 1024); gemm(nc, 1024, 3072, seg3=True); attn(nc, nc, 1024, 64, False)
        gemm(nc, 1024, 1024); ln(nc, 1024); gemm(nc, 1024, 4096); gemm(nc, 4096, 1024)
    ln(nc, 1024); gemm(nc, 1024, 384)
    n = nc + nt
    for l in range(12):
        nq = nt if l == 11 else n
        ln(n, 384); gemm(n, 384, 1152, True, seg3=True); attn(n, nq, 384, 32, not a.no_p8)
        gemm(nq, 384, 384, True); ln(nq, 384); gemm(nq, 384, 1536, True); gemm(nq, 1536, 384, True)
    ln(nt, 384); gemm(nt, 384, 1024, True)
    return sum(t.values()), t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', default='2,2,2')
    ap.add_argument('--mhz', type=float, default=200)
    ap.add_argument('--ln-passes', type=int, default=3)
    ap.add_argument('--a-overlap', action='store_true')
    ap.add_argument('--pred8-gemm', action='store_true')
    ap.add_argument('--proportional', action='store_true')
    ap.add_argument('--attn-tiles', default='1,1,1', help='which tiles run attention (e.g. 1,0,1)')
    ap.add_argument('--no-p8', action='store_true', help='predictor attention in 16-bit (no packed mode)')
    ap.add_argument('--gemm-tiles', default='1,1,1', help='which tiles run GEMMs and LayerNorm (e.g. 1,0,1)')
    a = ap.parse_args()
    a.rows = [int(x) for x in a.rows.split(',')]
    a.attn_tiles = [int(x) for x in a.attn_tiles.split(',')]
    a.gemm_tiles = [int(x) for x in a.gemm_tiles.split(',')]
    lat = {}
    for name, nc, nt in (('small', 512, 1536), ('large', 2048, 6144)):
        tot, p = model(nc, nt, a)
        lat[name] = tot / (a.mhz * 1e6)
        print(f"{name}: {lat[name]:.3f} s  " + "  ".join(f"{k} {v / tot:5.1%}" for k, v in p.items()))
    print(f"geomean {math.sqrt(lat['small'] * lat['large']):.3f} s  (rows {a.rows}, {a.mhz:.0f} MHz)")


if __name__ == '__main__':
    main()
