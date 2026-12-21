#!/usr/bin/env python3
"""Bucket proxy/analyze_routed.tcl's fail_paths.txt by clock, tile, module and SLR crossing.

usage: fail_buckets.py fail_paths.txt [N]
"""
import collections
import re
import sys


def unit(cell):
    """A readable name for where a cell lives: tile + HLS module (loop numbers kept)."""
    if not cell:
        return "?"
    if "_sc" in cell or "smartconnect" in cell or "_rs/" in cell:
        m = re.search(r"(m_axi_gmem\d+_sc(?:_rs)?|pcis_\w+|ocl_sc)", cell)
        return "shell-side " + (m.group(1) if m else "interconnect")
    tile = re.search(r"tile_seq_(\d)", cell)
    t = f"tile{tile.group(1)}" if tile else "top"
    mods = re.findall(r"grp_([A-Za-z0-9_]+?)_fu_\d+", cell)
    mod = mods[-1] if mods else cell.split("/")[-2] if "/" in cell else cell
    mod = re.sub(r"_(true|false)", "", mod)
    return f"{t}:{mod}"


def main():
    rows = []
    with open(sys.argv[1]) as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 9:
                continue
            rows.append(dict(slack=float(p[0]), clk=p[1], lv=int(p[2]), rp=int(p[3]), fo=int(p[4]),
                             ss=p[5], es=p[6], s=p[7], e=p[8]))
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    print(f"{len(rows)} failing endpoints (worst {min(r['slack'] for r in rows):.3f} ns)" if rows else "none")
    for title, key in (("clock", lambda r: r["clk"]),
                       ("endpoint unit", lambda r: unit(r["e"])),
                       ("startpoint unit", lambda r: unit(r["s"])),
                       ("SLR (start->end)", lambda r: f"{r['ss']}->{r['es']}")):
        c = collections.Counter(key(r) for r in rows)
        w = collections.defaultdict(float)
        for r in rows:
            w[key(r)] = min(w[key(r)], r["slack"])
        print(f"\n== by {title}")
        for k, v in c.most_common(n):
            print(f"  {v:7d}  worst {w[k]:7.3f}  {k}")
    print("\n== worst 10")
    for r in sorted(rows, key=lambda r: r["slack"])[:10]:
        print(f"  {r['slack']:.3f} L{r['lv']} route{r['rp']}% fo{r['fo']} {r['ss']}->{r['es']}  {unit(r['s'])} -> {unit(r['e'])}")


if __name__ == "__main__":
    main()
