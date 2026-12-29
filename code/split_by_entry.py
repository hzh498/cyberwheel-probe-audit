"""按攻击者入口子网拆分逐局结果（需要 eval_defense.py --per-episode 的输出）。

用法：python split_by_entry.py <结果.jsonl> [--metrics real_downtime,first_real_impact,red_on_decoy]
"""
import argparse
import json
import sys

import numpy as np


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--metrics", default="real_downtime,first_real_impact,red_on_decoy,decoys_touched,late_deploy_frac")
    a = ap.parse_args()
    mets = a.metrics.split(",")
    print("| 防守方 | 攻击者 | 入口子网 | 局数 | " + " | ".join(mets) + " |")
    print("|---" * (4 + len(mets)) + "|")
    for line in open(a.path, encoding="utf-8"):
        r = json.loads(line)
        rows = r.get("rows")
        if not rows:
            continue
        entries = [k for k in rows[0] if k.startswith("entry@")]
        for e in entries:
            sel = [x for x in rows if x[e] == 1.0]
            if not sel:
                continue
            cells = []
            for mname in mets:
                v = np.array([x[mname] for x in sel], dtype=float)
                v = v[~np.isnan(v)]
                if len(v) == 0:
                    cells.append("—")
                elif mname in ("real_downtime", "red_on_decoy", "late_deploy_frac"):
                    cells.append(f"{100 * v.mean():.1f}%")
                else:
                    cells.append(f"{v.mean():.1f}")
            blue = r["blue"].split("/")[-2] if r["blue"].startswith("ppo:") else r["blue"]
            print(f"| {blue} | {r['red']} | {e[6:]} | {len(sel)} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
