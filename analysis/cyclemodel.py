#!/usr/bin/env python3
"""Cycle model of the implemented kernel (loop trip counts of kernel/*.h), per op class.

  cyclemodel.py [--tm 2] [--mhz 250] [--pred-attn-x 1] [--enc-attn-x 1] [--overlap 0]

GEMM (gemm.h): per super-tile of ms = A_BEATS / KB rows: A load KB * max(16, rows/TM) * TM
(x2 for FP32 A) cycles, then for each of N/32 column tiles KB * max(16, ceil(rows/TM)) compute
cycles, or the FP32 weight tile load (2 K beats) if longer (prefetch is overlapped).
Attention (attention.h): per head K load HB * n, then per 8-query tile max(qk, pv) where
qk = n / kpc (kpc = 4 / HB) and pv = (n / 32) * (hd / 4); V^T load 2 * HB * n.
LayerNorm (units.h): 3 passes x 2 beats per (row, 32-col block) + small.
--overlap 1: attention overlapped with the proj+MLP GEMMs of the same layer (row streaming);
--overlap 2: the QKV GEMM of head h+1 overlapped with the attention of head h.
"""
import argparse
import math

A_BEATS = 65536
EPI_EL = 8      # epilogue lanes: a row of a 32-column tile takes 32 / EL cycles
LN_FUSED = False   # v9: statistics from the GEMM epilogue, LayerNorm = one normalising pass


def gemm(rows, K, N, tm, a_fp32=False):
    KB = K // 32
    ms = A_BEATS // KB
    cyc = 0
    for r0 in range(0, rows, ms):
        r = min(ms, rows - r0)
        mg = max(16, math.ceil(r / tm))
        cyc += KB * mg * tm * (2 if a_fp32 else 1)          # A load
        per_tile = max(KB * mg, 2 * K, (32 // EPI_EL) * r)  # compute / weight tile read / epilogue
        cyc += (N // 32) * per_tile
    return cyc


def attention(n, nq, d, hd, x=1.0):
    HB = hd // 32
    kpc = 4 // HB
    heads = d // hd
    tiles = math.ceil(nq / 8)
    qk = n / kpc / x
    pv = (n / 32) * (hd / 4) / x
    per_head = HB * n + 2 * HB * n + tiles * max(qk, pv)
    return heads * per_head


LN_II = 1
LN_BEATS = 1   # cycles per (row, 32-col block) per pass: 1 with the two-port read (v5), 2 before


def layernorm(rows, d, fused=None):
    passes = 1 if (LN_FUSED if fused is None else fused) else 3
    return passes * LN_BEATS * rows * (d // 32) * LN_II + 2 * d // 16 + 2 * rows


def model(nc, nt, tm, pred_x, enc_x, overlap):
    n = nc + nt
    parts = dict(enc_gemm=0, enc_attn=0, pred_gemm=0, pred_attn=0, ln=0, other=0)
    parts['other'] += gemm(nc, 1536, 1024, tm, a_fp32=True) + 96 * nc
    for _ in range(24):
        qkv = gemm(nc, 1024, 3072, tm)
        at = attention(nc, nc, 1024, 64, enc_x)
        rest = gemm(nc, 1024, 1024, tm) + gemm(nc, 1024, 4096, tm) + gemm(nc, 4096, 1024, tm)
        parts['enc_gemm'] += qkv + rest
        parts['enc_attn'] += max(0, at - rest) if overlap == 1 else max(0, at - qkv * 15 / 16) if overlap == 2 else at
        parts['ln'] += 2 * layernorm(nc, 1024)
    parts['ln'] += layernorm(nc, 1024)
    parts['other'] += gemm(nc, 1024, 384, tm) + 2 * n * 12
    for l in range(12):
        nq = nt if l == 11 else n
        qkv = gemm(n, 384, 1152, tm)
        at = attention(n, nq, 384, 32, pred_x)
        rest = gemm(nq, 384, 384, tm) + gemm(nq, 384, 1536, tm) + gemm(nq, 1536, 384, tm)
        parts['pred_gemm'] += qkv + rest
        parts['pred_attn'] += max(0, at - rest) if overlap == 1 else max(0, at - qkv * 11 / 12) if overlap == 2 else at
        parts['ln'] += layernorm(n, 384, LN_FUSED and l > 0) + layernorm(nq, 384)
    parts['other'] += layernorm(nt, 384) + gemm(nt, 384, 1024, tm)
    return parts


def n_chunks(rows):
    return 4 if rows >= 2048 else 2 if rows >= 1024 else 1


def chunk_list(rows, chunks=None):
    nch = (chunks or n_chunks)(rows)
    cs = ((rows + nch - 1) // nch + 7) // 8 * 8
    return [min(cs, rows - r0) for r0 in range(0, rows, cs)]


def attn_chunk(n, cr, d, hd, x, load):
    HB = hd // 32
    heads = d // hd
    qk = n / (4 // HB) / x
    pv = (n / 32) * (hd / 4) / x
    return heads * ((3 * HB * n if load else 0) + math.ceil(cr / 8) * max(qk, pv))


def model_chunked(nc, nt, tm, pred_x, enc_x, chunks=None):
    """The v7+ schedule: per phase the attention side runs the layer's query chunks back to
    back; the GEMM side runs each chunk's tail (proj, LN2, fc1, fc2) once its chunk is done,
    then LN1 + q/k/v of the next layer. Returns the phase-sum and the busy parts."""
    n = nc + nt
    parts = dict(gemm=0, ln=0, attn_exposed=0, other=0)
    t = gemm(nc, 1536, 1024, tm, a_fp32=True) + 96 * nc            # phase 0
    t += layernorm(nc, 1024) + gemm(nc, 1024, 3072, tm)
    parts['other'] += 96 * nc
    parts['gemm'] += t - 96 * nc
    layers = [(0, 1024, 64, 4096, nc, nc, enc_x)] * 24
    layers += [(1, 384, 32, 1536, n, nt if l == 11 else n, pred_x) for l in range(12)]
    for i, (pr, d, hd, mlp, rows, nq, x) in enumerate(layers):
        fa = 0       # attention side finish time of the current chunk
        g = 0        # GEMM side time
        busy = 0
        for k, cr in enumerate(chunk_list(nq, chunks)):
            fa += attn_chunk(rows, cr, d, hd, x, k == 0)
            tail = gemm(cr, d, d, tm) + gemm(cr, d, mlp, tm) + gemm(cr, mlp, d, tm)
            ln2 = layernorm(cr, d)
            g = max(g, fa) + tail + ln2
            busy += tail + ln2
            parts['gemm'] += tail
            parts['ln'] += ln2
        # next layer head, or transitions
        if i == 23:
            h = layernorm(nc, 1024) + gemm(nc, 1024, 384, tm) + 2 * n * 12
            nl = layernorm(n, 384, False) + gemm(n, 384, 1152, tm)
            parts['other'] += h; parts['ln'] += layernorm(n, 384, False); parts['gemm'] += gemm(n, 384, 1152, tm)
            h += nl
        elif i == len(layers) - 1:
            h = layernorm(nt, 384) + gemm(nt, 384, 1024, tm)
            parts['other'] += h
        else:
            npr, nd = layers[i + 1][0], layers[i + 1][1]
            ln1 = layernorm(layers[i + 1][4], nd)
            qkv = gemm(layers[i + 1][4], nd, 3 * nd, tm)
            parts['ln'] += ln1; parts['gemm'] += qkv
            h = ln1 + qkv
        g += h
        busy += h
        parts['attn_exposed'] += max(g, fa) - busy
        t += max(g, fa)
    return t, parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tm', type=int, default=2)
    ap.add_argument('--mhz', type=float, default=250)
    ap.add_argument('--pred-attn-x', type=float, default=1.0)
    ap.add_argument('--enc-attn-x', type=float, default=1.0)
    ap.add_argument('--overlap', type=int, default=0)
    ap.add_argument('--ln-beats', type=int, default=1)
    ap.add_argument('--ln-fused', action='store_true')
    ap.add_argument('--epi-el', type=int, default=8)
    ap.add_argument('--ln-ii', type=int, default=1, help='LayerNorm pass loop II (v4 hardware: ~145, not pipelined)')
    ap.add_argument('--chunked', action='store_true', help='v7+ chunk schedule (ignores --overlap)')
    ap.add_argument('--min-chunk', type=int, default=0, help='chunk rule: chunks of about this many rows')
    a = ap.parse_args()
    global LN_II, LN_BEATS, LN_FUSED, EPI_EL
    LN_II, LN_BEATS, LN_FUSED, EPI_EL = a.ln_ii, a.ln_beats, a.ln_fused, a.epi_el
    lat = {}
    for name, nc, nt in (('small', 512, 1536), ('large', 2048, 6144)):
        if a.chunked:
            ch = (lambda r: max(1, r // a.min_chunk)) if a.min_chunk else None
            tot, p = model_chunked(nc, nt, a.tm, a.pred_attn_x, a.enc_attn_x, ch)
        else:
            p = model(nc, nt, a.tm, a.pred_attn_x, a.enc_attn_x, a.overlap)
            tot = sum(p.values())
        lat[name] = tot / (a.mhz * 1e6)
        print(f"{name}: {lat[name]:.3f} s  " + "  ".join(f"{k} {v / tot:5.1%}" for k, v in p.items()))
    print(f"geomean {math.sqrt(lat['small'] * lat['large']):.3f} s at {a.mhz} MHz")


if __name__ == '__main__':
    main()
