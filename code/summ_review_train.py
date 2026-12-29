"""Summarize the action-space conditions with and without the decoy-location observation
(2026-12-10 supplementary training). Combines seeds 1-3 from the earlier runs (summary only)
with the new runs (seeds 4-5, and all loc* seeds, with per-episode rows).

Usage (project root): python -I -X utf8 code/summ_review_train.py [--per-seed]
Rows are realistic names, fixed simulator, each policy evaluated with the masks it was trained with.
"""
import argparse
import glob
import json
import re
from collections import defaultdict

import numpy as np

NO_DEF = 64.7  # 论文定义：不防御 64.7% 减去对 late 探测攻击者的停机比例
OLD = ["trained_fixedsim_fix", "greedy_fixedal_fix", "trained_capr_fix", "greedy_capr_fix",
       "trained_capv_fix", "greedy_capv_fix", "trained_capn_fix", "greedy_capn_fix"]
# condition -> (removal, budget, observation)
COND = {
    "fixed": ("free", "penalty", "count"), "locf": ("free", "penalty", "count + location"),
    "capr": ("free", "mask", "count"), "locr": ("free", "mask", "count + location"),
    "capv": ("valid only", "mask", "count"), "locv": ("valid only", "mask", "count + location"),
    "capn": ("masked", "mask", "count"),
}
ORDER = ["fixed", "locf", "capr", "locr", "capv", "locv", "capn"]


def lead_median(rows):
    fd = np.array([r["first_decoy_touch"] for r in rows], float)
    fi = np.array([r["first_real_impact"] for r in rows], float)
    w = fd < fi
    return float(np.median((fi - fd)[w])) if w.any() else float("nan")


def load():
    files = [f"results/{f}.jsonl" for f in OLD] + sorted(glob.glob("results/review_train_*.jsonl"))
    cells = defaultdict(dict)  # (cond, mode, seed) -> red -> record
    for f in files:
        try:
            lines = open(f, encoding="utf-8").readlines()
        except FileNotFoundError:
            continue
        for line in lines:
            r = json.loads(line)
            if r.get("decoy_names") != "realistic" or r.get("leak_mask"):
                continue
            m = re.search(r"/(fixed|locf|capr|locr|capv|locv|capn)_aligned_s(\d)/", r["blue"])
            if not m or r["red"] not in ("official", "bfs", "late"):
                continue
            mode = "most probable" if r.get("greedy") else "sampled"
            cells[(m.group(1), mode, int(m.group(2)))][r["red"]] = r
    return cells


def fmt_range(v, f="{:.1f}"):
    v = [x for x in v if x == x]
    if not v:
        return "—"
    lo, hi = min(v), max(v)
    return f.format(lo) if abs(hi - lo) < 1e-9 else f"{f.format(lo)}–{f.format(hi)}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per-seed", action="store_true")
    a = p.parse_args()
    cells = load()
    print(f"{'cond':<6} {'removal':<10} {'budget':<8} {'obs':<17} {'actions':<14} n  official          "
          f"mean±sd      retained          late%    dep/rem               holds  warn(off)  lead(off)")
    for c in ORDER:
        for mode in ("sampled", "most probable"):
            seeds = sorted(s for (cc, mm, s) in cells if cc == c and mm == mode)
            if not seeds:
                continue
            off, ret, late, dep, rem, warn, lead, hold = [], [], [], [], [], [], [], 0
            for s in seeds:
                d = cells[(c, mode, s)]
                if "official" not in d or "late" not in d:
                    continue
                so, sl = d["official"]["summary"], d["late"]["summary"]
                off.append(100 * so["real_downtime"]["mean"])
                ret.append(NO_DEF - 100 * sl["real_downtime"]["mean"])
                lf = (so.get("late_deploy_frac") or {}).get("mean", float("nan"))
                late.append(100 * lf)
                dep.append(so["decoys_deployed"]["mean"])
                rem.append(so["decoys_removed"]["mean"])
                warn.append(100 * so["early_warning"]["mean"])
                lead.append(lead_median(d["official"]["rows"]) if "rows" in d["official"] else float("nan"))
                hold += so["decoys_removed"]["mean"] < 1.0
                if a.per_seed:
                    print(f"   {c} s{s} {mode:<14} off={off[-1]:5.1f} bfs={100 * d['bfs']['summary']['real_downtime']['mean'] if 'bfs' in d else float('nan'):5.1f} "
                          f"late={100 * sl['real_downtime']['mean']:5.1f} ret={ret[-1]:+5.1f} late%={late[-1]:4.0f} "
                          f"dep={dep[-1]:5.1f} rem={rem[-1]:5.1f} warn={warn[-1]:5.1f} lead={lead[-1]:4.1f} "
                          f"dmz={so.get('dep@dmz_subnet', {}).get('mean', float('nan')):.1f} "
                          f"user={so.get('dep@user_subnet1', {}).get('mean', float('nan')):.1f} "
                          f"srv={so.get('dep@server_subnet1', {}).get('mean', float('nan')):.1f}")
            n = len(off)
            rm, rb, ob = COND[c]
            print(f"{c:<6} {rm:<10} {rb:<8} {ob:<17} {mode:<14} {n}  {fmt_range(off):<17} "
                  f"{np.mean(off):5.1f}±{np.std(off, ddof=1) if n > 1 else 0:4.1f}  {fmt_range(ret, '{:+.1f}'):<17} "
                  f"{fmt_range(late, '{:.0f}'):<8} {fmt_range(dep):>10}/{fmt_range(rem):<10} {hold}/{n}    "
                  f"{fmt_range(warn, '{:.0f}'):<10} {fmt_range(lead, '{:.0f}')}")


if __name__ == "__main__":
    main()
