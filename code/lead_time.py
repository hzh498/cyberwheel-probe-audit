"""Warning lead time from per-episode evaluation records (eval_defense.py --per-episode).

Lead time of an episode = first_real_impact - first_decoy_touch, defined for warned episodes
(first_decoy_touch < first_real_impact). An episode without any real compromise has
first_real_impact = episode length (100), so its lead time is censored at the episode end;
we report how many warned episodes are censored.

Usage (project root):
  python -I -X utf8 code/lead_time.py results/a.jsonl [results/b.jsonl ...] [--filter SUBSTR] [--csv out.csv]
Prints one line per (file, defender, attacker, settings) record that has per-episode rows.
"""
import argparse
import csv
import json

import numpy as np


def stats(rows, steps=100, thresholds=(5, 10, 20)):
    fd = np.array([r["first_decoy_touch"] for r in rows], dtype=float)
    fi = np.array([r["first_real_impact"] for r in rows], dtype=float)
    warned = fd < fi
    lead = (fi - fd)[warned]
    out = {
        "n": len(rows),
        "warn": warned.mean(),
        "lead_median": float(np.median(lead)) if lead.size else float("nan"),
        "lead_q1": float(np.percentile(lead, 25)) if lead.size else float("nan"),
        "lead_q3": float(np.percentile(lead, 75)) if lead.size else float("nan"),
        "censored": float((fi[warned] >= steps).mean()) if lead.size else float("nan"),
        "first_impact_mean": fi.mean(),
    }
    for t in thresholds:
        # share of ALL episodes in which the warning arrives at least t steps before the first compromise
        out[f"warn_ge{t}"] = float(((fi - fd) >= t)[warned].sum() / len(rows))
    # bootstrap 95% CI of the median lead time over warned episodes
    if lead.size > 1:
        rng = np.random.default_rng(0)
        meds = [np.median(rng.choice(lead, lead.size)) for _ in range(2000)]
        out["lead_ci"] = (float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5)))
    else:
        out["lead_ci"] = (float("nan"), float("nan"))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--filter", default="")
    p.add_argument("--csv")
    a = p.parse_args()
    table = []
    for f in a.files:
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if "rows" not in r:
                continue
            tag = " ".join(
                k for k in ("fix_sweep", "leak_mask", "no_remove", "cap_mask", "valid_remove", "greedy", "loc_obs")
                if r.get(k)
            )
            key = f"{r['network'][:3]} {r['blue']} {r['red']} {r.get('decoy_names', '')} {r.get('decoy_order', '')} {tag}"
            if a.filter and a.filter not in key:
                continue
            s = stats(r["rows"])
            table.append({"file": f, "key": key, **{k: v for k, v in s.items() if k != "lead_ci"},
                          "lead_ci_lo": s["lead_ci"][0], "lead_ci_hi": s["lead_ci"][1]})
            print(f"{key[:95]:<95} warn={s['warn']:.3f} lead med={s['lead_median']:5.1f} "
                  f"[{s['lead_q1']:.0f},{s['lead_q3']:.0f}] ci=({s['lead_ci'][0]:.1f},{s['lead_ci'][1]:.1f}) "
                  f">=5:{s['warn_ge5']:.3f} >=10:{s['warn_ge10']:.3f} >=20:{s['warn_ge20']:.3f} "
                  f"cens={s['censored']:.2f}")
    if a.csv and table:
        with open(a.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)


if __name__ == "__main__":
    main()
