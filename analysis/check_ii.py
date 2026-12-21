#!/usr/bin/env python3
"""Flag loops that are not pipelined or miss their II target, from Vitis HLS csynth reports.

  check_ii.py HLS_PROJECT_DIR [TILE_H]     (TILE_H: the tile.h the project was built from)

Reads every <sol>/syn/report/*_csynth.rpt loop table ("Loop Name | latency | iteration
latency | II achieved | II target | trip count | pipelined") and prints the loops whose
pipelining is 'no' or whose achieved II exceeds the target. Exit status 1 if any.
Outer loops (unknown iteration latency '?', they contain subloops) are not flagged.

Also checks the GEMM matrix-unit loop (tile.h mu_step, in every core with GEM = true) against
the accumulator reuse distance: acc1 is declared free of loop-carried dependences, which holds
only while the loop's iteration latency (pipeline depth) is below ACC_DIST, the minimum number
of iterations before a row's accumulator is read again. At depth 50 with ACC_DIST 48, RTL
co-simulation computed wrong columns (C simulation cannot see it); the v11 builds have depth 45.
"""
import re
import sys
from pathlib import Path


TILE_H = Path(__file__).resolve().parent.parent / 'kernel' / 'tile.h'


def acc_checks(root, tile_h):
    """(report, loop, problem) for GEMM matrix-unit loops whose depth reaches ACC_DIST."""
    src = Path(tile_h).read_text()
    acc_dist = int(re.search(r'const int ACC_DIST = (\d+);', src).group(1))
    line = 1 + src[:src.index('for (int t = 0; t < pro + len + SKW; ++t)')].count('\n')
    out, found = [], 0
    for rpt in sorted(root.rglob(f'core_*_Pipeline_VITIS_LOOP_{line}_*_csynth.rpt')):
        m = re.match(r'core_\d+_(true|false)_(true|false)_', rpt.name)
        if not m or m.group(2) != 'true':
            continue
        for l in rpt.read_text(errors='replace').splitlines():
            mm = re.match(r'\s*\|-?\s*(VITIS_LOOP_\S+)\s*\|(.*)\|\s*$', l)
            if mm:
                cols = [c.strip() for c in mm.group(2).split('|')]
                if len(cols) > 2 and cols[2].isdigit():
                    found += 1
                    if int(cols[2]) >= acc_dist:
                        out.append((rpt.name, mm.group(1), f'depth {cols[2]} >= ACC_DIST {acc_dist} (acc1 RAW hazard)'))
    return out, found, acc_dist


def main():
    root = Path(sys.argv[1])
    bad = []
    for rpt in sorted(root.rglob('*_csynth.rpt')):
        for line in rpt.read_text(errors='replace').splitlines():
            m = re.match(r'\s*\|(-|o)\s+(\S+)\s*\|(.*)\|\s*$', line)
            if not m:
                continue
            cols = [c.strip() for c in m.group(3).split('|')]
            if len(cols) < 6:
                continue
            name, pipelined = m.group(2), cols[-1]
            ach, tgt = cols[-4], cols[-3]
            if pipelined.startswith('no') and tgt not in ('-', ''):
                bad.append((rpt.name, name, f'not pipelined (target II {tgt})'))
            elif pipelined.startswith('no') and cols[2] not in ('-', '', '?') and ach == '-' and m.group(1) == '-':
                # innermost loop requested pipelined but HLS reports no pipelining
                bad.append((rpt.name, name, f'not pipelined, iteration latency {cols[2]}'))
            elif ach.isdigit() and tgt.isdigit() and int(ach) > int(tgt):
                bad.append((rpt.name, name, f'II {ach} > target {tgt}'))
    seen = set()
    for r, n, why in bad:
        if (n, why) in seen:
            continue
        seen.add((n, why))
        print(f'{r:70s} {n:45s} {why}')
    acc, found, acc_dist = acc_checks(root, sys.argv[2] if len(sys.argv) > 2 else TILE_H)
    for r, n, why in acc:
        print(f'{r:70s} {n:45s} {why}')
    print(f'{len(seen)} flagged loop(s); {found} GEMM matrix loop(s) checked against ACC_DIST {acc_dist}, {len(acc)} too deep')
    return 1 if seen or acc else 0


if __name__ == '__main__':
    sys.exit(main())
