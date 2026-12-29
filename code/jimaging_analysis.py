"""Journal of Imaging 审稿补充实验的汇总（2026-12-12）。

用法（项目根目录）：python -I -X utf8 code/jimaging_analysis.py
读 results/jimg_*.jsonl 以及原有的 results/review15_scripted.jsonl、results/review100_scripted.jsonl，
输出到屏幕，并写 results/jimaging_summary.md。
"""
import glob
import json
import os
from collections import OrderedDict

import numpy as np

R = "results"
OUT = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    OUT.append(s)


def load(path):
    recs = []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if "rows" in r:
            recs.append(r)
    return recs


def key(r):
    tag = "+".join(k for k in ("fix_sweep", "leak_mask", "no_remove", "cap_mask", "greedy") if r.get(k))
    b = r["blue"].replace("../cw_fixed/cyberwheel/data/models/", "").replace("cyberwheel/data/models/", "")
    b = b.replace("/blue_agent.pt", "").replace("ppo:", "")
    return f"{b} | {r['red']} | {tag}"


def arr(rows, k):
    return np.array([np.nan if r.get(k) is None else r[k] for r in rows], dtype=float)


def lead(rows):
    fd, fi = arr(rows, "first_decoy_touch"), arr(rows, "first_real_impact")
    w = fd < fi
    L = np.where(w, fi - fd, -1.0)
    return w, L, fi


def paired(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    return d.mean(), 1.96 * d.std(ddof=1) / np.sqrt(len(d))


def row_stats(r):
    rows = r["rows"]
    w, L, fi = lead(rows)
    lf = arr(rows, "late_deploy_frac")
    return OrderedDict(
        down=arr(rows, "real_downtime").mean() * 100,
        comp=arr(rows, "real_impacted").mean(),
        warn=w.mean() * 100,
        lead_med=float(np.median(L[w])) if w.any() else float("nan"),
        ge10=(L >= 10).mean() * 100,
        ge20=(L >= 20).mean() * 100,
        cens=int((fi[w] >= 100).sum()),
        late=np.nanmean(lf) * 100 if np.isfinite(lf).any() else float("nan"),
        dep=arr(rows, "decoys_deployed").mean(),
        rem=arr(rows, "decoys_removed").mean(),
        held=arr(rows, "held_end").mean() if "held_end" in rows[0] else float("nan"),
        full6_med=float(np.median(arr(rows, "full6_step"))) if "full6_step" in rows[0] else float("nan"),
        full6_frac=float((arr(rows, "full6_step") < 100).mean() * 100) if "full6_step" in rows[0] else float("nan"),
        first_touch_med_warned=float(np.median(arr(rows, "first_decoy_touch")[w])) if w.any() else float("nan"),
        iface=int(arr(rows, "iface_mismatch_steps").sum()) if "iface_mismatch_steps" in rows[0] else -1,
        rawmis=int(arr(rows, "raw_alert_mismatch").sum()) if "raw_alert_mismatch" in rows[0] else -1,
        alerts=float(arr(rows, "raw_alerts").mean()) if "raw_alerts" in rows[0] else -1,
    )


def fmt(s):
    return (f"down={s['down']:.1f} comp={s['comp']:.2f} warn={s['warn']:.1f} lead={s['lead_med']:.1f} "
            f">=10:{s['ge10']:.1f} >=20:{s['ge20']:.1f} cens={s['cens']} late={s['late']:.1f} "
            f"dep={s['dep']:.2f} rem={s['rem']:.2f} held={s['held']:.2f} full6med={s['full6_med']:.0f} "
            f"full6%={s['full6_frac']:.0f} touch|w={s['first_touch_med_warned']:.1f} "
            f"iface={s['iface']} rawmis={s['rawmis']} alerts/ep={s['alerts']:.0f}")


def main():
    recs = {}
    for f in sorted(glob.glob(os.path.join(R, "jimg_*.jsonl"))):
        for r in load(f):
            recs[(os.path.basename(f), key(r), r["network"][:3])] = r
    for f in ("review15_scripted.jsonl", "review100_scripted.jsonl"):
        for r in load(os.path.join(R, f)):
            recs[(f, key(r), r["network"][:3])] = r

    say("# 全部单元")
    for k, r in recs.items():
        say(f"{k[0]:<26} {k[2]} {k[1][:70]:<70} {fmt(row_stats(r))}")

    def get(fname, blue_sub, red, tag=None, net=None):
        for (f, k, n), r in recs.items():
            b, rd, tg = k.split(" | ")
            if f == fname and b == blue_sub and rd == red and (tag is None or tg == tag) and (net is None or n == net):
                return r
        return None

    say("\n# 原始告警接口核对")
    tot_steps = tot_mis = tot_dep = tot_raw = 0
    for (f, k, n), r in recs.items():
        rows = r["rows"]
        if "iface_mismatch_steps" not in rows[0]:
            continue
        tot_steps += 100 * len(rows)
        tot_mis += int(arr(rows, "iface_mismatch_steps").sum())
        tot_dep += int(arr(rows, "decoys_deployed").sum())
        tot_raw += int(arr(rows, "raw_alert_mismatch").sum())
    say(f"steps={tot_steps} iface_mismatch={tot_mis} deployments={tot_dep} raw_alert_vs_swept_mismatch={tot_raw}")

    say("\n# 配对差（Ahead − 静态 DMZ），响应时间覆盖率与停机/攻陷")
    pairs = [
        ("review15_scripted.jsonl", "ahead:5:5", "static:dmz_subnet:5", "15-"),
        ("review15_scripted.jsonl", "ahead:6:6", "static:dmz_subnet:6", "15-"),
        ("review100_scripted.jsonl", "ahead:10:10",
         "static:" + "+".join(["dmz_subnet", "dmz_subnet2"] * 5) + ":10", "100"),
        ("review100_scripted.jsonl", "ahead:20:20",
         "static:" + "+".join(["dmz_subnet", "dmz_subnet2"] * 5) + ":20", "100"),
    ]
    for f, a, b, net in pairs:
        for red in ("official", "bfs"):
            ra, rb = get(f, a, red, net=net), get(f, b, red, net=net)
            if ra is None or rb is None:
                say("missing", f, a, b, red)
                continue
            _, La, _ = lead(ra["rows"])
            _, Lb, _ = lead(rb["rows"])
            out = []
            for t in (10, 20):
                m, h = paired((La >= t) * 100.0, (Lb >= t) * 100.0)
                out.append(f">={t}: {np.mean(La >= t)*100:.1f} vs {np.mean(Lb >= t)*100:.1f} (diff {m:+.1f} ± {h:.1f})")
            met = "real_downtime" if net == "15-" else "real_impacted"
            sc = 100 if net == "15-" else 1
            m, h = paired(arr(ra["rows"], met) * sc, arr(rb["rows"], met) * sc)
            say(f"{net} {a} vs static {red}: " + "; ".join(out) + f"; {met} diff {m:+.2f} ± {h:.2f}")

    say("\n# Masked PPO 的覆盖率（对比 static 6 in DMZ）")
    rs6 = {red: get("review15_scripted.jsonl", "static:dmz_subnet:6", red) for red in ("official", "bfs")}
    for s in (1, 2, 3):
        for red in ("official", "bfs"):
            r = get("jimg_capnm.jsonl", f"capnm_aligned_s{s}", red)
            if r is None:
                continue
            La = lead(r["rows"])[1]
            Lb = lead(rs6[red]["rows"])[1]
            m20, h20 = paired((La >= 20) * 100.0, (Lb >= 20) * 100.0)
            say(f"capnm s{s} {red}: {fmt(row_stats(r))} | >=20 diff vs static6 {m20:+.1f} ± {h20:.1f}")

    say("\n# 表 3 配对差：原版 vs 修复后模拟器（官方 PPO，真实命名，official 攻击者）")
    for s in (1, 2, 3):
        a = get("jimg_sim_orig.jsonl", f"official_s{s}", "official")
        b = get("jimg_sim_fixed.jsonl", f"official_s{s}", "official")
        n = get("jimg_sim_fixed.jsonl", "none", "official")
        if a is None or b is None:
            continue
        m, h = paired(arr(b["rows"], "real_downtime") * 100, arr(a["rows"], "real_downtime") * 100)
        m1, h1 = paired(arr(n["rows"], "real_downtime") * 100, arr(a["rows"], "real_downtime") * 100)
        m2, h2 = paired(arr(n["rows"], "real_downtime") * 100, arr(b["rows"], "real_downtime") * 100)
        say(f"s{s}: orig {row_stats(a)['down']:.1f} fixed {row_stats(b)['down']:.1f}; fixed−orig {m:+.1f} ± {h:.1f}; "
            f"reduction orig {m1:.1f} ± {h1:.1f}; reduction fixed {m2:.1f} ± {h2:.1f}")

    open(os.path.join(R, "jimaging_summary.md"), "w", encoding="utf-8").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
