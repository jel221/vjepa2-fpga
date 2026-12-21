#!/usr/bin/env python3
"""Config C with attention / GEMM overlap (model). Per layer: LN1 + q/k/v as now (tiles 0, 2), then
C query chunks: step s runs attention of chunk s (tile 1, or tiles 1 and 2) while proj, LN2, fc1,
fc2 of chunk s - 1 run row-split on the GEMM tiles (tiles 0 and 2, or tile 0 alone). K / V of
every head is reloaded per chunk (3 n HB cycles). TTM = 2, A load overlapped, one-pass LN.
  overlap_model.py [--mhz 200] [--chunks 1,2,4,8] [--kv-free]
"""
import argparse, math

def gemm_rows(rows, K, N):           # one tile, all columns, rows rows
    return (N // 32) * (K // 32) * max(16, math.ceil(rows / 2)) * max(1.0, 32 / max(16, math.ceil(rows / 2)) * 0)  # W bound below
def gemm_t(rows, K, N):
    mg = max(16, math.ceil(rows / 2))
    cyc = (K // 32) * mg
    return (N // 32) * max(cyc, K)   # W stream: K beats per column tile at one beat per cycle

def attn_t(n, nq, hd, heads, kv=True):
    HB = hd // 32; nsb = n // 32; nqb = math.ceil(nq / 64)
    step = max(64, HB * 64)
    return heads * ((3 * n * HB if kv else 0) + nqb * (64 * HB + (nsb + 2) * step + 64 * HB))

def ln_t(rows, d): return rows * d / 16

def layer(n, nq, d, hd, mlp, C, policy, kv):
    H = d // hd
    # phase A: LN1 rows split over 3 tiles, q/k/v column split over tiles 0, 2
    a = ln_t(math.ceil(n / 3), d) + gemm_t(n, d, 3 * d) / 2
    if C == 0:     # current schedule: attention on tiles 1, 2; GEMMs column split on 0, 2
        b = attn_t(n, nq, hd, math.ceil(H / 2), kv) + (gemm_t(nq, d, d) + gemm_t(nq, d, mlp) + gemm_t(nq, mlp, d)) / 2 + ln_t(math.ceil(nq / 3), d)
        return a + b
    q = math.ceil(nq / C)
    if policy == 'gemm2':      # tile 1 attention, tiles 0 and 2 split the chunk's rows
        at = attn_t(n, q, hd, H, kv)
        r = math.ceil(q / 2)
    else:                      # tiles 1, 2 attention (heads split), tile 0 the chunk's rows
        at = attn_t(n, q, hd, math.ceil(H / 2), kv)
        r = q
    g = gemm_t(r, d, d) + ln_t(r, d) + gemm_t(r, d, mlp) + gemm_t(r, mlp, d)
    return a + at + (C - 1) * max(at, g) + g

def total(nc, nt, C, kv):
    t = 0
    for _ in range(24):
        t += min(layer(nc, nc, 1024, 64, 4096, C, p, kv) for p in ('gemm2', 'attn2')) if C else layer(nc, nc, 1024, 64, 4096, 0, None, kv)
    n = nc + nt
    for l in range(12):
        nq = nt if l == 11 else n
        t += min(layer(n, nq, 384, 32, 1536, C, p, kv) for p in ('gemm2', 'attn2')) if C else layer(n, nq, 384, 32, 1536, 0, None, kv)
    t += gemm_t(nc, 1536, 1024) / 2 + gemm_t(nt, 384, 1024) / 2   # patch embed, predictor out (rough)
    return t

ap = argparse.ArgumentParser(); ap.add_argument('--mhz', type=float, default=200)
ap.add_argument('--chunks', default='0,1,2,4,8'); ap.add_argument('--kv-free', action='store_true')
a = ap.parse_args()
for C in [int(x) for x in a.chunks.split(',')]:
    s = total(512, 1536, C, not a.kv_free) / a.mhz / 1e6; l = total(2048, 6144, C, not a.kv_free) / a.mhz / 1e6
    print(f"chunks {C}: small {s:.3f} large {l:.3f} geomean {math.sqrt(s * l):.3f}")
