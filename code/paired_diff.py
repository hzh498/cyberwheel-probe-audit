"""Paired differences between two evaluation cells (same episode seeds), with 95% CIs.

Usage (project root):
  python -I -X utf8 code/paired_diff.py <file> "<blue A>" "<blue B>" [--red official,bfs] [--metric real_downtime]
Cells are matched on (blue, red); episodes are paired by index (seed 10000 + i in both cells).
Reports mean(A - B), a normal-approximation 95% CI and a paired bootstrap 95% CI.
"""
import argparse
import json

import numpy as np


def load(files):
    cells = {}
    for f in files:
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if "rows" in r:
                cells[(r["blue"], r["red"])] = r
    return cells


def diff(a_rows, b_rows, metric, scale):
    assert len(a_rows) == len(b_rows)
    d = np.array([x[metric] - y[metric] for x, y in zip(a_rows, b_rows)], dtype=float) * scale
    n = len(d)
    half = 1.96 * d.std(ddof=1) / np.sqrt(n)
    rng = np.random.default_rng(0)
    boots = [rng.choice(d, n).mean() for _ in range(5000)]
    return d.mean(), half, np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("file", nargs="+")
    p.add_argument("--pair", action="append", nargs=2, metavar=("A", "B"), required=True)
    p.add_argument("--red", default="official,bfs")
    p.add_argument("--metric", default="real_downtime")
    a = p.parse_args()
    cells = load(a.file)
    scale = 100.0 if a.metric in ("real_downtime", "early_warning") else 1.0
    for A, B in a.pair:
        for red in a.red.split(","):
            if (A, red) not in cells or (B, red) not in cells:
                print(f"missing {A} / {B} / {red}")
                continue
            m, h, lo, hi = diff(cells[(A, red)]["rows"], cells[(B, red)]["rows"], a.metric, scale)
            print(f"{a.metric:<14} {red:<8} {A[:34]:<34} - {B[:34]:<34} = {m:+6.2f} ± {h:4.2f}  boot [{lo:+.2f}, {hi:+.2f}]")


if __name__ == "__main__":
    main()
