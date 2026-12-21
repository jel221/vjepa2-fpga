#!/usr/bin/env python3
"""First-order latency model of the accelerator for the two test shapes.

  perfmodel.py [--macs 4096] [--mhz 250] [--exp 64] [--hbm-gbs 300] [--wbytes 1] [--abytes 2]

Every matrix product runs on one GEMM engine of `macs` multiply-accumulates per cycle;
time per op = max(compute at engine efficiency `eff`, HBM traffic / bandwidth).
Softmax exponentials run on `exp` units per cycle, overlapped with the QK/PV products
(the attention time is the max of the two). Numbers are estimates for planning only.
"""
import argparse

ENC = dict(d=1024, heads=16, hd=64, mlp=4096, layers=24)
PRED = dict(d=384, heads=12, hd=32, mlp=1536, layers=12)
CASES = {'small': dict(ctx=512, tgt=1536), 'large': dict(ctx=2048, tgt=6144)}


def stack_ops(n, s, wbytes, abytes):
    """List of (name, MACs, HBM bytes, exps) per layer of one transformer stack."""
    d, m = s['d'], s['mlp']
    ops = [
        ('qkv', n * d * 3 * d, 3 * d * d * wbytes + n * d * abytes + 3 * n * d * abytes, 0),
        ('attn', 2 * n * n * d, 0, s['heads'] * n * n),  # q,k,v resident on chip per head
        ('proj', n * d * d, d * d * wbytes + 2 * n * d * abytes, 0),
        ('fc1', n * d * m, d * m * wbytes + n * d * abytes + n * m * abytes, 0),
        ('fc2', n * m * d, m * d * wbytes + n * m * abytes + n * d * abytes, 0),
    ]
    return ops


def model(case, a):
    n_enc, n_pred = case['ctx'], case['ctx'] + case['tgt']
    clk = a.mhz * 1e6
    bw = a.hbm_gbs * 1e9
    rows, total = {}, 0.0
    for tag, n, s in (('enc', n_enc, ENC), ('pred', n_pred, PRED)):
        for name, macs, byts, exps in stack_ops(n, s, a.wbytes, a.abytes):
            engine = a.pred_macs if (tag == 'pred' and a.pred_macs) else a.macs
            t_mac = macs / (engine * a.eff * clk)
            t_mem = byts / bw
            t_exp = exps / (a.exp * clk)
            t = max(t_mac, t_mem, t_exp) * s['layers']
            rows[f'{tag}.{name}'] = (t, 'mac' if t_mac >= max(t_mem, t_exp) else 'mem' if t_mem >= t_exp else 'exp')
            total += t
    patch = n_enc * 1536 * 1024 / (a.macs * a.eff * clk)
    total += patch
    rows['patch'] = (patch, 'mac')
    return total, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--macs', type=int, default=4096)
    ap.add_argument('--pred-macs', type=int, help='MACs/cycle in the predictor (8-bit packing: 2x)')
    ap.add_argument('--mhz', type=float, default=250)
    ap.add_argument('--exp', type=int, default=64)
    ap.add_argument('--hbm-gbs', type=float, default=300)
    ap.add_argument('--wbytes', type=float, default=1)
    ap.add_argument('--abytes', type=float, default=2)
    ap.add_argument('--eff', type=float, default=0.8, help='GEMM engine utilisation')
    a = ap.parse_args()
    times = {}
    for name, case in CASES.items():
        total, rows = model(case, a)
        times[name] = total
        print(f'== {name}: {total * 1e3:.0f} ms')
        for k, (t, bound) in sorted(rows.items(), key=lambda kv: -kv[1][0]):
            print(f'   {k:10s} {t * 1e3:8.1f} ms  ({bound}-bound)')
    print(f'geomean: {(times["small"] * times["large"]) ** 0.5 * 1e3:.0f} ms')


if __name__ == '__main__':
    main()
